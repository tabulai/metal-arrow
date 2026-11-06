"""GPU-only Q8 latency immediately after a same-route primer; pair the two routes.

Use --primary with a completed four-engine Q8 result to pin the fixture, native
builds and oracle. Optional input and library paths may locate matching copies.
"""
import argparse
from contextlib import ExitStack
import gc
import json
from pathlib import Path
import platform
import statistics

import pyarrow as pa
import pyarrow.feather as feather

from bench.h2o_input import sha256
from bench.h2o_q2_paired import open_context
from bench.h2o_q8_paired import COLS, TOP, check_result, direct_top_two, old_sort
from bench.h2o_run import timed


def matched_file(path, digest):
    path = path.resolve(strict=True)
    if sha256(path) != digest:
        raise ValueError(f"SHA-256 differs from primary Q8 run: {path}")
    return path


def sample(run, context, expected):
    # Collect and read counters BEFORE the primer. No validation, GC call or
    # counter read separates release of its full output from the timed call.
    gc.collect()
    before = context.counters()
    primer = run()
    del primer
    ms, answer = timed(run)
    counters = {k: v - before[k] for k, v in context.counters().items()}
    if counters["gpu_operations"] < 2 or counters["gpu_dispatches"] < 2:
        raise AssertionError("No GPU work recorded across both Q8 calls")
    return {"ms": ms, "validation": check_result(answer, expected),
            "counters_for_primer_and_measured_call": counters}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, required=True, help="Completed 10m.json or 100m.json")
    parser.add_argument("--scratch", type=Path, required=True, help="Polars oracle directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--baseline-library", type=Path)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--pairs", type=int, default=6)
    args = parser.parse_args()
    if args.pairs < 2 or args.pairs % 2:
        parser.error("--pairs must be a positive even count of at least two")

    primary = json.loads(args.primary.read_text())
    if primary["harness_sha256"] != sha256(Path(__file__).with_name("h2o_q8_paired.py")):
        raise ValueError("The primary Q8 harness differs from the source that produced the results")
    path = matched_file(args.input or Path(primary["input"]), primary["input_sha256"])
    oracle = matched_file(args.scratch / f"{path.stem}-q8-polars.feather", primary["polars_oracle_sha256"])
    table = feather.read_table(path, columns=list(COLS), memory_map=True)
    expected = feather.read_table(oracle, memory_map=True)
    if len(table) != primary["input_rows"] or len(expected) != primary["rounds"][0]["arms"]["direct"]["validation"]["rows"]:
        raise ValueError("Input or output shape differs from the primary Q8 run")
    pa.set_cpu_count(primary["pyarrow_threads"])
    result = {
        "diagnostic": "Q8 wall time after an immediately preceding same-route query",
        "primary": str(args.primary.resolve()), "primary_sha256": sha256(args.primary),
        "harness_sha256": sha256(Path(__file__)), "primary_harness_sha256": primary["harness_sha256"],
        "input": str(path), "input_sha256": primary["input_sha256"], "polars_oracle_sha256": primary["polars_oracle_sha256"],
        "input_rows": len(table), "output_rows": len(expected), "cardinality": primary["cardinality"],
        "python": platform.python_version(), "platform": platform.platform(), "pyarrow": pa.__version__,
        "pyarrow_threads": pa.cpu_count(), "pairs": [], "setup": {},
    }
    with ExitStack() as resources:
        contexts, calls = {}, {}
        for route, override, symbol in (("sort", args.baseline_library, "ma_cpu_sort_positions"), ("direct", args.library, TOP)):
            old = primary["setup"][route]
            library = (override or Path(old["library"])).resolve(strict=True)
            context, info = open_context(library, symbol, resources)
            if info["library_sha256"] != old["library_sha256"]:
                raise ValueError(f"{route} library SHA-256 differs from the primary run")
            contexts[route] = context
            if route == "sort":
                setup, calls[route] = timed(lambda: old_sort(table, context, library, resources))
                copied = table.nbytes
            else:
                setup, (calls[route], copied) = timed(lambda: direct_top_two(table, context, primary["cardinality"], resources))
            result["setup"][route] = {**info, "ms": setup, "input_snapshot_bytes": copied}

        for pair in range(args.pairs):
            order = ("sort", "direct") if pair % 2 == 0 else ("direct", "sort")
            samples = {arm: sample(calls[arm], contexts[arm], expected) for arm in order}
            result["pairs"].append({"order": order, "arms": samples})
            print(f"pair {pair + 1}: " + ", ".join(f"{arm} {samples[arm]['ms']:.2f} ms" for arm in order), flush=True)
    for stat, fn in (("median_ms", statistics.median), ("min_ms", min), ("max_ms", max)):
        result[stat] = {arm: fn(p["arms"][arm]["ms"] for p in result["pairs"]) for arm in ("sort","direct")}
    result["speedup_ratio_of_medians"] = result["median_ms"]["sort"] / result["median_ms"]["direct"]
    result["direct_wins"] = sum(p["arms"]["direct"]["ms"] < p["arms"]["sort"]["ms"] for p in result["pairs"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    staging = args.out.with_suffix(".partial")
    staging.write_text(json.dumps(result, indent=2) + "\n")
    staging.replace(args.out)
    print(json.dumps(result["median_ms"]), flush=True)


if __name__ == "__main__":
    main()
