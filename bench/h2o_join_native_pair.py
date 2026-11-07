"""Controlled 10M J5 native packing experiment with identical Python code.

One warmup per library, then four paired rounds in AB/BA/AB/BA order. Each
library therefore has four timed calls. Every complete pandas result is checked
against the original independent Polars row-index reference and source payloads.
This diagnostic does not replace the final four-arm benchmark.
"""
import argparse
import json
from pathlib import Path
from statistics import median

import metal_arrow as ma
import pyarrow as pa

from bench.h2o_input import sha256
from bench.h2o_join_replay import (ROOT, load_package, open_context, prepare_case,
                                  record, save, utc_now)
from bench.h2o_q7_import_paired import python_identity

FIRST_COMMIT = "f7963443481cdf187f1c072947048712c41121ab"
FIRST_LIBRARY_SHA256 = "0ec4b126e9b645a32407361b9ec4657508c36416de983b7815598f976d6b4e46"
FIRST_PYTHON_SHA256 = "a9486c55e3f89ab52ff9bce4f308288b252c4839ec1d375b23fa7a5f93898f45"
SYMBOL = "ma_chunked_inner_gather_i32"


def contract(dispatches):
    return {"residency": {"unregistered_imports": 14, "imported_bytes": 540000000},
            "counters": {"gpu_operations": 1, "gpu_dispatches": dispatches, "gpu_command_buffers": 3}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--first-root", type=Path, required=True)
    parser.add_argument("--first-library", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True, help="New packed native library")
    parser.add_argument("--packed-dispatches", type=int, default=7)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.packed_dispatches < 1:
        parser.error("--packed-dispatches must be positive")
    manifest = json.loads(args.manifest.read_text())
    if manifest["tier"] != "10m" or manifest["input_rows"] != 10000000:
        parser.error("This controlled experiment is limited to canonical 10M J5")
    out = args.out.resolve()
    if out.exists() or out.with_suffix(".partial").exists():
        parser.error("Choose a fresh result path")
    if Path(ma.__file__).resolve().parent != ROOT / "python/metal_arrow":
        parser.error("Set PYTHONPATH to this checkout's python directory")
    started = utc_now()
    pa.set_cpu_count(20)
    left, right, oracle, info, _ = prepare_case(args.manifest, "j5", args.scratch, out.stem)
    first, first_identity = load_package(args.first_root)
    candidate_identity = python_identity(ROOT)
    if (first_identity["commit"] != FIRST_COMMIT or first_identity["source_status"]
            or first_identity["python_sha256"] != FIRST_PYTHON_SHA256
            or candidate_identity["source_status"]
            or candidate_identity["python_sha256"] != FIRST_PYTHON_SHA256):
        raise ValueError("Both Python packages must match the frozen first implementation exactly")
    first_context, first_native = open_context(
        first, args.first_library, symbols=(SYMBOL,), expected_sha256=FIRST_LIBRARY_SHA256)
    packed_context, packed_native = open_context(ma, args.library, symbols=(SYMBOL,))
    if (first_context.handle == packed_context.handle
            or first_native["library_sha256"] == packed_native["library_sha256"]):
        raise ValueError("The experiment needs independent contexts and distinct native builds")
    packages = {"first": first, "packed": ma}
    contracts = {"first": contract(6), "packed": contract(args.packed_dispatches)}
    report = {**info, "started_at_utc": started,
              "source": {"first": first_identity, "packed": candidate_identity},
              "native": {"first": first_native, "packed": packed_native},
              "snapshot_contracts": contracts, "instrumentation": "none",
              "harness_sha256": sha256(Path(__file__)),
              "replay_source_sha256": sha256(Path(__file__).with_name("h2o_join_replay.py")),
              "timing": "Identical public join_unique pandas input/output call, including fresh key and payload snapshots and writable pandas result construction",
              "schedule": "One warmup per library; four paired rounds AB/BA/AB/BA",
              "warmups": {}, "rounds": []}

    def sample(arm):
        package = packages[arm]
        return record(lambda: package.join_unique(left, right, on="id3", how="inner",
                                                 execution="gpu", output="pandas"),
                      oracle, module=package, contract=contracts[arm])

    save(report, out)
    for arm in packages:
        report["warmups"][arm] = sample(arm)
        print(f"warmup {arm}: {report['warmups'][arm]['ms']:.2f} ms", flush=True)
        save(report, out)
    for order in (("first", "packed"), ("packed", "first")) * 2:
        row = {"order": list(order), "arms": {}}
        report["rounds"].append(row)
        for arm in order:
            row["arms"][arm] = sample(arm)
            save(report, out)
        print("  ".join(f"{arm}: {row['arms'][arm]['ms']:.2f} ms" for arm in order), flush=True)
    report["median_ms"] = {arm: median(row["arms"][arm]["ms"] for row in report["rounds"])
                           for arm in packages}
    report["range_ms"] = {arm: [min(row["arms"][arm]["ms"] for row in report["rounds"]),
                                max(row["arms"][arm]["ms"] for row in report["rounds"])]
                          for arm in packages}
    ratios = [row["arms"]["first"]["ms"] / row["arms"]["packed"]["ms"] for row in report["rounds"]]
    report["paired"] = {"packed_wins": sum(ratio > 1 for ratio in ratios),
                        "first_over_packed_ratios": ratios, "median_ratio": median(ratios),
                        "min_ratio": min(ratios), "max_ratio": max(ratios)}
    report["completed_at_utc"] = utc_now()
    save(report, out, final=True)
    print(json.dumps({"median_ms": report["median_ms"], "paired": report["paired"]}), flush=True)


if __name__ == "__main__":
    main()
