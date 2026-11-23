"""Audit the Parquet revenue fixture, ordered answers, adjacent pairs, and timed GPU dispatch deltas."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from bench.polars_relational import parquet_revenue as bench
from bench.polars_relational.parquet_revenue_fixture import FACT, DIMENSION, row_digest
from bench.polars_relational.revenue_sweep import QUERIES, REGIMES, schedule
from bench.polars_relational.verify_revenue_sweep import _check_dispatch, _check_provenance, _digest, _require


def _check_fixture(fixture):
    rows, groupsize = fixture["fact_rows"], fixture["row_group_rows"]
    blocks, first_seed = fixture["blocks"], fixture["input_seed"]
    _require(fixture["revision"] == 1 and type(rows) is int and type(groupsize) is int
             and groupsize > 0 and rows >= max(64, 2 * groupsize) and fixture["dimension_rows"] == rows // 8,
             "invalid fixture dimensions")
    _require(type(blocks) is int and blocks > 0 and type(first_seed) is int and first_seed >= 0,
             "invalid block count or input seed")
    seeds = {str(n) for n in range(first_seed, first_seed + 2 * blocks)}
    _require(set(fixture["datasets"]) == seeds, "missing or unexpected Parquet file sets")
    files = set()
    for seed, dataset in fixture["datasets"].items():
        for role, columns in (("fact", FACT), ("dimension", DIMENSION)):
            entry = dataset[role]
            count = rows if role == "fact" else rows // 8
            _require(entry["file"] == f"{role}-{seed}.parquet" and entry["rows"] == count and entry["bytes"] > 0
                     and entry["row_groups"] == math.ceil(count / groupsize)
                     and entry["columns"] == list(columns) and entry["projected_columns"] == list(columns[:2]),
                     f"incorrect Parquet metadata for {role} seed {seed}")
            sha = entry["sha256"]
            _require(_digest(sha) and sha not in files, "missing or reused file content hash")
            files.add(sha)
        fact = dataset["fact"]
        _require(fact["prunable_row_groups"] >= math.ceil(fact["row_groups"] / 4)
                 and fact["mixed_row_groups"] > 0 and fact["entirely_positive_row_groups"] >= 0
                 and sum(fact[k] for k in ("prunable_row_groups", "mixed_row_groups", "entirely_positive_row_groups"))
                 == fact["row_groups"], "inconsistent row-group statistics")
        oracle = dataset["oracle"]
        groups = oracle["ordered_groups"]
        regions = [region for region, _, _ in groups if region is not None]
        _require(regions == sorted(set(regions)) and all(0 <= region < min(rows // 8, 128) for region in regions),
                 "invalid oracle region ordering")
        _require(all(type(n) is int and n > 0 and type(total) is int and total >= n for _, n, total in groups)
                 and sum(n for _, n, _ in groups) == oracle["selected_rows"] <= rows, "invalid oracle totals")
        null_counts = [n for region, n, _ in groups if region is None]
        _require((null_counts == [oracle["unmatched_rows"]] and groups[-1][0] is None)
                 or (not null_counts and oracle["unmatched_rows"] == 0), "invalid null-region group")
        for query in QUERIES:
            _require(row_digest(bench.expected_rows(oracle, query)) == oracle["output_sha256"][query],
                     f"incorrect oracle digest for {query}")


def _check_result(sample, name, query, dataset):
    columns = [{"name": "region_id", "dtype": "Int64"}]
    if query == "orders_revenue":
        columns.append({"name": "orders", "dtype": "UInt32"})
    columns.append({"name": "revenue", "dtype": "Int64"})
    oracle = dataset["oracle"]
    _require(sample[name] == {"rows": len(oracle["ordered_groups"]), "schema": columns,
                              "output_sha256": oracle["output_sha256"][query]},
             f"{query} schema or ordered result differs from file oracle")


def check_run(report, workload):
    _require(report["workload"] == workload and report["revision"] == 1 and report.get("utc_start")
             and report.get("utc_end"), "incomplete Parquet qualification")
    _require(report["cache_policy"] == bench.CACHE_POLICY and report["versions"]["1.44.2"]["polars"] == "1.44.2",
             "missing cache protocol or incorrect Polars version")
    _check_provenance(report)
    _require(_digest(report["engine_provenance"]["adapter_sha256"].get("python/metal_arrow/_polars_parquet.py")),
             "missing Parquet reader adapter hash")
    for name in ("parquet_revenue", "parquet_revenue_fixture"):
        _require(_digest(report["source_sha256"].get(f"bench/polars_relational/{name}.py")), "missing source hash")


def check_manifest(fixture, manifest_hash):
    encoded = (json.dumps(fixture, indent=2) + "\n").encode()
    _require(hashlib.sha256(encoded).hexdigest() == manifest_hash, "fixture manifest hash mismatch")
    _check_fixture(fixture)


def paired_timings(report, fixtures, sizes, blocks, input_seed):
    """Validate the global trial order and input receipts before comparing paired durations."""
    jobs = schedule(sizes, blocks, report["schedule_seed"], input_seed)
    _require(len(report["samples"]) == 8 * blocks * len(sizes), "incomplete paired trials")
    times = {}
    pids = set()
    extensions = set()
    for sample, job in zip(report["samples"], jobs, strict=True):
        _require(all(sample[k] == v for k, v in job.items()), "trial differs from seeded paired schedule")
        pid = sample["pid"]
        _require(type(pid) is int and pid > 0 and pid not in pids, "missing or reused worker PID")
        pids.add(pid)
        query, regime, mode = job["query"], job["regime"], job["mode"]
        rows = job["fact_rows"]
        fixture = fixtures[rows]
        elapsed = sample["elapsed_ms"]
        _require(type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed > 0, "invalid duration")
        times[(rows, query, regime, mode, job["block"])] = elapsed
        sources = {"timed": job["seed"]}
        if "warm_seed" in job:
            sources["warm"] = job["warm_seed"]
        else:
            _require(not any(k.startswith("warm_") for k in sample), "first use includes warm-up")
        _require(set(sample["pre_read_sha256"]) == set(sources), "missing pre-read receipt")
        for purpose, seed in sources.items():
            dataset = fixture["datasets"][str(seed)]
            _require(sample["pre_read_sha256"][purpose] == {r: dataset[r]["sha256"] for r in ("fact", "dimension")},
                     "pre-read file fingerprint differs from the fixture")
            _check_result(sample, "verification" if purpose == "timed" else "warm_verification", query, dataset)
        if mode == "engine":
            _check_dispatch(sample["engine_execution"], sample["native_counters"]["gpu_dispatches"])
            if "warm_seed" in job:
                _check_dispatch(sample["warm_engine_execution"], sample["warm_gpu_dispatches"])
            extension = sample["native_extension_sha256"]
            _require(extension is None or _digest(extension), "invalid native extension fingerprint")
            extensions.add(extension)
        else:
            _require(not {"engine_execution", "native_counters", "native_extension_sha256",
                          "warm_engine_execution", "warm_gpu_dispatches"}.intersection(sample),
                     "stock trial carried native instrumentation")
    _require(len(extensions) == 1, "inconsistent native extension fingerprints")

    results = []
    for rows in sorted(sizes):
        for query in QUERIES:
            for regime in REGIMES:
                stock, engine = ([times[rows, query, regime, mode, b] for b in range(1, blocks + 1)]
                                 for mode in ("lazy", "engine"))
                ratios = [s / e for s, e in zip(stock, engine, strict=True)]
                results.append({"fact_rows": rows, "blocks": blocks, "query": query, "regime": regime,
                                "stock_median_ms": median(stock), "engine_median_ms": median(engine),
                                "median_paired_stock_over_engine": median(ratios),
                                "engine_beats_stock_blocks": sum(r > 1 for r in ratios)})
    return results


def verify(report):
    check_run(report, "polars-parquet-revenue")
    fixture = report["fixture"]
    check_manifest(fixture, report["fixture_manifest_sha256"])
    blocks, rows = fixture["blocks"], fixture["fact_rows"]
    timings = paired_timings(report, {rows: fixture}, [rows], blocks, fixture["input_seed"])
    results = [{k: v for k, v in cell.items() if k not in ("blocks", "fact_rows")} for cell in timings]
    return {"physical_engine_dispatch_verified": True, "blocks": blocks, "fact_rows": rows, "timings": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    opener = gzip.open if args.report.suffix == ".gz" else open
    try:
        with opener(args.report, "rt") as stream:
            summary = verify(json.load(stream))
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"Report did not verify: {error}\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
