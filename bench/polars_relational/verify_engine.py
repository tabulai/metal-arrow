"""Audit the 16M-row stock, direct Metal and lazy MetalEngine benchmark."""
import argparse
import gzip
import json
import math
from pathlib import Path
from statistics import median

from bench.polars_relational.baseline import MANIFEST


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(report):
    manifest = json.loads(MANIFEST.read_text())
    expected = manifest["binding"]
    query = report.get("query", "star")  # Early reports qualify the full star query.
    _require(query in ("star", "revenue", "orders_revenue"), "unrecognized star query")
    size = expected["size"]
    version = "1.44.2"
    _require(report["workload"] == manifest["id"] and report["revision"] == manifest["revision"]
             and report["size"] == size and report.get("utc_end"), "missing completed binding workload")
    _require(report["versions"][version]["polars"] == version, "incorrect Polars version")
    oracle = report["oracle"]
    p2 = json.loads(MANIFEST.with_name(manifest["input_manifest"]).read_text())
    _require(oracle["input_sha256"] == p2["cases"][size]["expected"]["input_sha256"],
             "input hashes differ from the frozen fixture")
    for name in ("size", "fact_rows", "dimension_rows", "selected_rows", "matched_rows", "unmatched_rows"):
        _require(oracle[name] == expected[name], f"wrong oracle {name}")
    _require(oracle["null_region_row"] == expected["star_null_region_row"] and
             oracle["groups"] == expected["star_groups"] and
             oracle["output_sha256"]["star"] == expected["star_rows_sha256"], "incorrect star oracle")
    expected_digest = expected[f"{query}_rows_sha256"]
    _require(oracle["output_sha256"].get(query) == expected_digest, f"incorrect {query} output oracle")
    expected_result = {"rows": expected["star_groups"], "output_sha256": expected_digest,
                       "schema": [{"name": name, "dtype": dtype} for name, dtype in expected[f"{query}_schema"]]}

    modes = ("lazy", "fused", "engine") if query == "star" else ("lazy", "engine")
    regimes = ("first", "repeated")
    trials = {}
    for sample in report["samples"]:
        mode = sample["mode"]
        if mode not in modes or sample["version"] != version or sample["workload"] != query:
            _require("query" not in report, f"unexpected trial in {query} report")
            continue
        block, regime, elapsed = sample["block"], sample["regime"], sample["elapsed_ms"]
        key = (block, regime, mode)
        _require(type(block) is int and block > 0 and regime in regimes and key not in trials,
                 f"invalid or duplicate trial {key}")
        _require(math.isfinite(elapsed) and elapsed > 0, f"invalid time for {key}")
        _require(sample["verification"] == expected_result, f"ordered result or schema mismatch for {key}")
        if mode == "lazy":
            _require("native_counters" not in sample and "engine_execution" not in sample,
                     f"stock trial has native instrumentation {key}")
        else:
            dispatches = sample.get("native_counters", {}).get("gpu_dispatches")
            _require(type(dispatches) is int and dispatches > 0, f"missing physical GPU dispatch for {key}")
        if mode == "engine":
            _require(sample.get("engine_execution", {}).get("backend") == "metal",
                     f"lazy engine delegated or missing for {key}")
        trials[key] = elapsed
    _require(trials, "missing binding samples")
    observed = max(key[0] for key in trials)
    blocks = report.get("requested_star_blocks", observed)
    _require(type(blocks) is int and blocks == observed and len(trials) == blocks * len(regimes) * len(modes),
             f"incomplete paired blocks for {query}")

    gaps = []
    if "requested_star_blocks" not in report:
        gaps.append("planned block count unavailable; checked all observed blocks")
    if not report.get("gpu_inventory"):
        gaps.append("GPU model unavailable")
    provenance = report.get("engine_provenance")
    if provenance is None:
        gaps.append("adapter source and optional pipeline archive fingerprints unavailable")
    else:
        _require(provenance["library_sha256"] == report["library_sha256"] and
                 provenance["git_head"] == report["git_head"], "inconsistent engine provenance")
        for name in ("_polars_engine", "_polars_star_plan", "_polars_join_validation", "polars"):
            _require(bool(provenance["adapter_sha256"].get(f"python/metal_arrow/{name}.py")),
                     f"missing source fingerprint for {name}")

    results = {}
    for regime in regimes:
        times = {mode: [trials[b, regime, mode] for b in range(1, blocks + 1)] for mode in modes}
        speedups = [stock / engine for stock, engine in zip(times["lazy"], times["engine"], strict=True)]
        results[regime] = {
            "median_ms": {mode: median(values) for mode, values in times.items()},
            "median_paired_stock_over_engine": median(speedups),
            "engine_beats_stock_blocks": sum(ratio > 1 for ratio in speedups),
        }
    dispatch_key = "physical_engine_and_direct_dispatch_verified" if "fused" in modes else "physical_engine_dispatch_verified"
    return {dispatch_key: True, "query": query, "blocks": blocks, "output_sha256": expected_digest,
            "provenance_gaps": gaps, "timings": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="baseline JSON or JSON.gz from the 16M star workload")
    args = parser.parse_args()
    opener = gzip.open if args.report.suffix == ".gz" else open
    try:
        with opener(args.report, "rt") as handle:
            result = verify(json.load(handle))
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"Report did not verify: {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
