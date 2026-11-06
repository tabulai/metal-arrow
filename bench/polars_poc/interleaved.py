"""Interleave two native libraries on the same seeded Polars workloads.

Each library runs in its own warm process. The coordinator runs one call at a
time in shuffled order, so GPU work does not overlap. It checks both results
against Polars before timing and records every wall, GPU and host-wait sample.
"""
import argparse
import hashlib
import json
import os
import random
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl
from polars.testing import assert_frame_equal, assert_series_equal

from bench.polars_poc.selection import ROOT, make_inputs, provenance
import metal_arrow.polars as mp
from metal_arrow._context import get_context


def worker(rows, seed, warmup, scenario):
    frame, indices, mask = make_inputs(rows, seed)
    if scenario == "nonnullable":
        frame = frame.fill_null(0)
        mask = mask.fill_null(False)
    elif scenario in ("sparse", "dense"):
        sparse = np.arange(rows, dtype=np.uint32) % 100 == 0
        mask = pl.Series("mask", sparse if scenario == "sparse" else ~sparse)
    series = frame["i64"]
    calls = {"series_filter": lambda: mp.filter(series, mask, execution="gpu"),
             "frame_filter": lambda: mp.filter(frame, mask, execution="gpu"),
             "frame_take": lambda: mp.take(frame, indices, execution="gpu"),
             "polars_series_filter": lambda: series.filter(mask),
             "polars_frame_filter": lambda: frame.filter(mask)}
    expected = {"series_filter": series.filter(mask), "frame_filter": frame.filter(mask),
                "frame_take": frame[indices], "polars_series_filter": series.filter(mask),
                "polars_frame_filter": frame.filter(mask)}
    context = get_context()
    for name, call in calls.items():
        before = context.counters()
        result = call()
        after = context.counters()
        if not name.startswith("polars_") and after["gpu_dispatches"] <= before["gpu_dispatches"]:
            raise RuntimeError(f"{name} did not dispatch on the GPU")
        check = assert_series_equal if isinstance(result, pl.Series) else assert_frame_equal
        check(result, expected[name], check_exact=True)
        del result
    del expected
    for _ in range(warmup):
        for call in calls.values():
            result = call()
            del result
    print(json.dumps({"ready": True, "provenance": provenance()}), flush=True)
    for line in sys.stdin:
        name = line.strip()
        if name == "quit":
            break
        before = context.counters()
        start = time.perf_counter_ns()
        result = calls[name]()
        wall = time.perf_counter_ns() - start
        after = context.counters()
        del result
        print(json.dumps({"wall_ms": wall / 1e6,
                          "gpu_ms": (after["gpu_time_ns"] - before["gpu_time_ns"]) / 1e6,
                          "host_wait_ms": (after["host_wait_ns"] - before["host_wait_ns"]) / 1e6,
                          "command_buffers": after["gpu_command_buffers"] - before["gpu_command_buffers"]}), flush=True)


def markdown(report):
    samples = report["samples"]
    def median(case, route):
        return statistics.median(sample["wall_ms"] for sample in samples[case][route])
    machine = report["evidence"]["after"]["provenance"]["machine"]
    lines = [f"# {report['title']} — {machine}", "",
             "Two warmed processes load the before and after libraries. Their calls are shuffled and run "
             "one at a time on the same device, using separate copies of the same seeded inputs. The Metal "
             "results are compared with Polars and GPU dispatch is checked before timing. The table gives median "
             f"wall time over {report['repeat']} calls, at {report['rows']:,} rows.", "",
             "| Workload | Before Metal ms | After Metal ms | Polars ms |",
             "|---|---:|---:|---:|"]
    for case, label, baseline in (("series_filter", "Series filter", "polars_series_filter"),
                                  ("frame_filter", "Four-column DataFrame filter", "polars_frame_filter"),
                                  ("frame_take", "Four-column DataFrame take (control)", None)):
        polars = f"{median(baseline, 'after'):.2f}" if baseline else "—"
        lines.append(f"| {label} | {median(case, 'before'):.2f} | {median(case, 'after'):.2f} | {polars} |")
    descriptions = {"default": "The filter mask is approximately half true with 2% nulls; values are 5% null. ",
                    "nonnullable": "The filter mask is approximately half true and inputs have no nulls. ",
                    "sparse": "The filter mask selects 1% of rows and has no nulls; values are 5% null. ",
                    "dense": "The filter mask selects 99% of rows and has no nulls; values are 5% null. "}
    lines += ["", "Foreign-input snapshots and conversion are included. Input generation and result destruction "
              "are excluded. " + descriptions[report["scenario"]] +
              "The control uses random take indices equal to half the input length. GPU pipelines and native "
              "buffer caches are warm, with no input residency. The JSON companion records "
              "individual wall, GPU and host-wait samples, "
              "library hashes, command-buffer counts, and environment details.", "",
              "Source hashes in the interleaved JSON describe the workspace at run time; the before library "
              "was saved before the kernel change. Its source and binary hashes are recorded in the "
              f"[before run]({report['before_evidence']}). "
              f"The separate [sequential comparison]({report['comparison']}) may show different "
              "absolute timings, so treat these as measurements of the stated workloads and conditions.", ""]
    return "\n".join(lines)


def coordinator(args):
    workers = {}
    try:
        for name, library in (("before", args.before), ("after", args.after)):
            env = os.environ.copy()
            env["MA_LIBRARY"] = str(library.resolve())
            env["PYTHONPATH"] = str(ROOT / "python") + os.pathsep + env.get("PYTHONPATH", "")
            command = [sys.executable, "-B", "-u", "-m", "bench.polars_poc.interleaved", "--worker",
                       "--rows", str(args.rows), "--seed", str(args.seed), "--warmup", str(args.warmup),
                       "--scenario", args.scenario]
            workers[name] = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.PIPE,
                                             stdout=subprocess.PIPE, text=True, bufsize=1)
        evidence = {name: json.loads(proc.stdout.readline()) for name, proc in workers.items()}
        if not all(record.get("ready") for record in evidence.values()):
            raise RuntimeError("a benchmark worker failed to initialize")
        samples = {case: {name: [] for name in workers} for case in
                   ("series_filter", "frame_filter", "frame_take", "polars_series_filter", "polars_frame_filter")}
        rng = random.Random(args.seed)
        for _ in range(args.repeat):
            cases = list(samples)
            rng.shuffle(cases)
            for case in cases:
                order = list(workers)
                rng.shuffle(order)
                for name in order:
                    proc = workers[name]
                    proc.stdin.write(case + "\n")
                    proc.stdin.flush()
                    line = proc.stdout.readline()
                    if not line:
                        raise RuntimeError(f"{name} worker exited while running {case}")
                    samples[case][name].append(json.loads(line))
        report = {"utc": datetime.now(timezone.utc).isoformat(), "rows": args.rows, "seed": args.seed,
                  "scenario": args.scenario,
                  "repeat": args.repeat, "warmup": args.warmup, "evidence": evidence, "samples": samples,
                  "title": args.title, "before_evidence": args.before_evidence, "comparison": args.comparison,
                  "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "source_hash_note": "Workspace at run time; saved before library predates the kernel change."}
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, indent=2) + "\n")
            args.out.with_suffix(".md").write_text(markdown(report))
        for case, groups in samples.items():
            med = {name: statistics.median(sample["wall_ms"] for sample in records) for name, records in groups.items()}
            print(f"{case}: before {med['before']:.2f} ms, after {med['after']:.2f} ms "
                  f"({med['before'] / med['after']:.2f}x)", flush=True)
    finally:
        for proc in workers.values():
            if proc.poll() is None:
                proc.stdin.write("quit\n")
                proc.stdin.flush()
                proc.wait(timeout=30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--before", type=Path)
    parser.add_argument("--after", type=Path)
    parser.add_argument("--rows", type=int, default=1 << 24)
    parser.add_argument("--repeat", type=int, default=15)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261105)
    parser.add_argument("--scenario", choices=("default", "nonnullable", "sparse", "dense"), default="default")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--title", default="Interleaved packed-filter comparison")
    parser.add_argument("--before-evidence", default="m4-max-2026-11-05-filter-before/selection.json")
    parser.add_argument("--comparison", default="m4-max-2026-11-05-filter-comparison.md")
    args = parser.parse_args()
    if args.rows < 2 or args.repeat < 1 or args.warmup < 1:
        parser.error("rows must be at least two; repeat and warmup must be positive")
    if args.worker:
        worker(args.rows, args.seed, args.warmup, args.scenario)
    else:
        if args.before is None or args.after is None:
            parser.error("--before and --after are required")
        coordinator(args)


if __name__ == "__main__":
    main()
