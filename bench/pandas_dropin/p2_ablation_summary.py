"""Summarize a completed unchanged-pandas R3 ablation report (JSON or JSON.gz).

    python3 -m bench.pandas_dropin.p2_ablation_summary report.json.gz --simultaneous --out summary.json
"""
import argparse
import gzip
import json
import math
from itertools import product
from pathlib import Path

import numpy as np

from .p2 import ABLATIONS, digest

SEED, RESAMPLES = 20261106, 100_000
FAMILY = 12
FAMILY_NOTE = (
    "Conservative planned family: eight stock/candidate contrasts (two hosts, two versions, two regimes), "
    "plus up to four shipped-adapter/candidate contrasts on pandas 3.0.5. Published R0 confirms the two "
    "M4 3.0.5 contrasts; pandas 3.1.1 excludes the shipped adapter on both hosts. The two M1 3.0.5 "
    "contrasts await its R0 oracle. This bound does not establish release qualification."
)


def paired_cells(report):
    if report.get("workload") != "pandas-p2" or report.get("complete") is not True or "failure" in report:
        raise ValueError("expected a completed pandas-p2 report without a worker or parity failure")
    if report.get("disabled_routes") != ABLATIONS:
        raise ValueError("expected an R3 report with all three single-route ablations")
    requested, n = report["requested"], report["repeat"]
    axes = [requested[key] for key in ("sizes", "variants", "regimes", "arms")]
    if type(n) is not int or n < 1 or any(not a or len(a) != len(set(a)) for a in axes):
        raise ValueError("invalid requested cells, arms or repetition count")
    arms = requested["arms"]
    required = {"stock", "candidate", *ABLATIONS}
    if not required <= set(arms) <= required | {"baseline"}:
        raise ValueError("expected stock, candidate and the three ablations, with optional baseline")
    cells = {key: {arm: [None] * n for arm in arms} for key in product(*axes[:3])}
    for row in report["trials"]:
        key = (row["size"], row["variant"], row["regime"])
        arm, pair, elapsed = row["arm"], row["pair"], row["elapsed_ms"]
        if key not in cells or arm not in arms or type(pair) is not int or not 0 <= pair < n:
            raise ValueError(f"unexpected trial {(key, arm, pair)}")
        if cells[key][arm][pair] is not None or not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError(f"duplicate trial or invalid elapsed_ms in {(key, arm, pair)}")
        cells[key][arm][pair] = row
    for key, by_arm in cells.items():
        for arm, rows in by_arm.items():
            if None in rows:
                raise ValueError(f"missing {arm} trial in {key}")
    return cells


def arm_summary(rows, arm, elapsed):
    process, native = "process_footprint", "native_charged"
    memory = {name: max(r["memory_budgets"][name]["peak_bytes"] for r in rows) for name in (process, native)}
    ranges = {}
    if arm not in ("stock", "baseline"):
        for op in ABLATIONS.values():
            counts = [r["relational_routes"][op]["gpu_dispatches"] for r in rows]
            if any(type(count) is not int or count < 0 for count in counts):
                raise ValueError(f"invalid timed {arm}/{op} GPU dispatch count")
            ranges[op] = [min(counts), max(counts)]
    # These totals include legacy native operations as well as the three R3 routes.
    totals = []
    for row in rows:
        def total(field):
            return ((row[field] or {}).get("native") or {}).get("gpu_dispatches", 0)

        totals.append(total("after") - total("before"))
    return {"median_ms": float(np.median(elapsed)), "p95_ms": float(sorted(elapsed)[math.ceil(.95 * len(rows)) - 1]),
            "peak_bytes": memory, "r3_gpu_dispatches_min_max": ranges,
            "total_gpu_dispatches_min_max": [min(totals), max(totals)]}


def comparisons(times, binding, simultaneous):
    candidate = times["candidate"]
    n = len(candidate)
    results = {}
    distributions = {}
    for arm, values in times.items():
        if arm != "candidate":
            results[arm] = {"median_ratio_to_candidate": float(np.median(values) / np.median(candidate)),
                            "pointwise_95pct_ci": None}
            if binding and simultaneous and arm in ("stock", "baseline"):
                results[arm]["bonferroni_95pct_ci"] = None
            if n > 1:
                distributions[arm] = np.empty(RESAMPLES)
    if n == 1:
        return results
    # Draw whole matched blocks. Share a draw across every arm in the cell
    # and bound temporary memory for larger studies.
    rng = np.random.Generator(np.random.PCG64(SEED))
    for start in range(0, RESAMPLES, 1000):
        draw = rng.integers(0, n, size=(1000, n))
        denominator = np.median(candidate[draw], axis=1)
        for arm, ratios in distributions.items():
            ratios[start:start + 1000] = np.median(times[arm][draw], axis=1) / denominator
    for arm, ratios in distributions.items():
        results[arm]["pointwise_95pct_ci"] = np.percentile(ratios, [2.5, 97.5]).tolist()
        if "bonferroni_95pct_ci" in results[arm]:
            tail = 2.5 / FAMILY
            results[arm]["bonferroni_95pct_ci"] = np.percentile(ratios, [tail, 100 - tail]).tolist()
    return results


def summarize(report, simultaneous):
    cells = paired_cells(report)
    output = {"chip": report["chip"], "versions": report["versions"], "manifest_sha256": report["manifest_sha256"],
              "runner_sha256": report["runner_sha256"], "seed": SEED, "resamples": RESAMPLES,
              "method": "Positive elapsed_ms. Nearest-rank p95. Ratio of arm medians over the candidate median. "
                        "Percentile CIs resample whole pairs within each cell. A single pair has no CI. "
                        "R3 dispatch ranges cover timed deltas only; the shipped adapter lacks these counters.",
              "over_budget": report["over_budget"], "cells": []}
    if simultaneous:
        output.update(simultaneous_family=FAMILY, simultaneous_family_basis=FAMILY_NOTE)
    for (size, variant, regime), by_arm in cells.items():
        times = {arm: np.array([row["elapsed_ms"] for row in rows]) for arm, rows in by_arm.items()}
        arms = {arm: arm_summary(rows, arm, times[arm]) for arm, rows in by_arm.items()}
        binding = size == "16M" and variant == "arrow" and regime in ("fresh", "resident")
        output["cells"].append({"size": size, "variant": variant, "regime": regime, "pairs": report["repeat"],
                                "binding_case": binding, "arms": arms,
                                "comparisons": comparisons(times, binding, simultaneous)})
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--out", type=Path, help="write JSON here (default: standard output)")
    parser.add_argument("--simultaneous", action="store_true", help="include conservative 12-contrast binding CIs")
    args = parser.parse_args()
    if args.out is not None and args.out.resolve() == args.report.resolve():
        parser.error("output must differ from input")
    try:
        opener = gzip.open if args.report.suffix == ".gz" else open
        with opener(args.report, "rt") as f:
            result = summarize(json.load(f), args.simultaneous)
        result["input_sha256"] = digest(args.report)
        data = json.dumps(result, indent=2, allow_nan=False) + "\n"
        if args.out is None:
            print(data, end="")
        else:
            args.out.write_text(data)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
