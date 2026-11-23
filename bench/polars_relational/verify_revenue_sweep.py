"""Verify paired fresh-frame revenue timings and summarize the sampled crossover."""
import argparse
from gzip import open as gzip_open
import json
import math
from pathlib import Path
import re
from statistics import median

from bench.polars_relational.revenue_sweep import QUERIES, REGIMES, schedule

MODES = ("lazy", "engine")
WORKLOADS = Path(__file__).resolve().parents[1] / "workloads"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _inputs(oracle):
    hashes = oracle["input_sha256"]
    for table, columns in (("fact", {"customer_id", "amount"}), ("dimension", {"customer_id", "region_id"})):
        _require(set(hashes[table]) == columns and all(_digest(h) for h in hashes[table].values()),
                 f"missing or invalid {table} input hashes")
    return hashes


def _check_result(oracle, verification, rows, query, binding):
    _require(oracle["size"] == rows and oracle["fact_rows"] == rows and
             oracle["dimension_rows"] == max(1, rows // 8), "incorrect input sizes")
    selected, matched, unmatched = (oracle[k] for k in ("selected_rows", "matched_rows", "unmatched_rows"))
    _require(all(type(n) is int and 0 <= n <= rows for n in (selected, matched, unmatched))
             and matched + unmatched == selected, "inconsistent oracle join counts")
    groups = oracle["groups"]
    _require(type(groups) is int and 0 <= groups <= min(selected, 129)
             and bool(groups) == bool(selected), "invalid oracle group count")
    _inputs(oracle)
    digest = oracle["output_sha256"][query]
    expected_schema = [{"name": name, "dtype": dtype} for name, dtype in binding[f"{query}_schema"]]
    _require(_digest(digest) and verification == {"rows": groups, "schema": expected_schema, "output_sha256": digest},
             "ordered output digest, group count or schema differs from the query oracle")


def _check_frozen(oracle, seed, p2, binding):
    # Block one's seed reproduces the previously frozen P2 cases wherever
    # both input cardinalities match. The 64M P2 case has a different dimension.
    if seed != p2["generator"]["seed"]:
        return
    for case in p2["cases"].values():
        if (oracle["fact_rows"], oracle["dimension_rows"]) == (case["fact_rows"], case["dimension_rows"]):
            expected = case["expected"]
            _require(all(oracle[k] == expected[k] for k in ("input_sha256", "selected_rows", "matched_rows",
                                                              "unmatched_rows")), "frozen P2 fixture mismatch")
    if oracle["fact_rows"] == binding["fact_rows"]:
        _require(oracle["groups"] == binding["star_groups"] and
                 oracle["null_region_row"] == binding["star_null_region_row"] and
                 all(oracle["output_sha256"][q] == binding[f"{q}_rows_sha256"] for q in QUERIES),
                 "frozen 16M revenue result mismatch")


def _check_dispatch(execution, dispatches):
    _require(execution.get("backend") == "metal", "engine trial used a fallback backend")
    _require(type(dispatches) is int and dispatches > 0, "missing positive native GPU dispatch count")


def _check_fresh(warm, timed, seed):
    for name in ("fact", "dimension"):
        fingerprints = timed["input_sha256"][name]
        if fingerprints != warm["input_sha256"][name]:
            continue
        # Very small deterministic tables can legitimately have identical values
        # across seeds, e.g. a single dimension row is always (0, 0).
        _require(timed[f"{name}_rows"] <= 32, f"warm and timed {name} input hashes are identical")
        from bench.polars_relational.fixture import build_sweep_oracle, make_sweep_frames
        rows = timed["fact_rows"]
        for input_seed in (seed, seed + 1):
            actual = build_sweep_oracle(rows, *make_sweep_frames(rows, input_seed))
            _require(actual.metadata["input_sha256"][name] == fingerprints, f"incorrect {name} input hash collision")


def _check_provenance(report):
    provenance = report["engine_provenance"]
    _require(isinstance(report["git_head"], str) and re.fullmatch(r"[0-9a-f]{40}", report["git_head"])
             and report["git_head"] == provenance["git_head"] and _digest(report["library_sha256"])
             and report["library_sha256"] == provenance["library_sha256"], "invalid native or git provenance")
    for name in ("_polars_engine", "_polars_star_plan", "_polars_join_validation", "polars"):
        _require(_digest(provenance["adapter_sha256"].get(f"python/metal_arrow/{name}.py")), "missing adapter hash")
    for name in ("fixture", "queries", "revenue_sweep", "baseline"):
        _require(_digest(report["source_sha256"].get(f"bench/polars_relational/{name}.py")), "missing benchmark hash")
    if "pipeline_archive" in provenance:
        archive = provenance["pipeline_archive"]
        _require(_digest(archive["sha256"]) and type(archive["size_bytes"]) is int and archive["size_bytes"] > 0,
                 "invalid pipeline archive fingerprint")


def verify(report):
    manifest = json.loads((WORKLOADS / "polars-relational-star.json").read_text())
    binding = manifest["binding"]
    p2 = json.loads((WORKLOADS / manifest["input_manifest"]).read_text())
    _require(report["workload"] == "polars-revenue-size-sweep" and report["revision"] == 1
             and report.get("utc_start") and report.get("utc_end"), "missing completed revenue size sweep")
    _check_provenance(report)
    _require(report["versions"]["1.44.2"]["polars"] == "1.44.2", "incorrect Polars version")
    _require(sorted(report["queries"]) == sorted(QUERIES), "incorrect sweep queries")
    sizes = sorted(report["sizes"])
    blocks, first_seed = report["blocks"], report["input_seed"]
    _require(sizes and all(type(n) is int and n > 0 for n in sizes) and len(set(sizes)) == len(sizes),
             "invalid sweep sizes")
    _require(type(blocks) is int and blocks > 0 and type(first_seed) is int and first_seed >= 0,
             "invalid block count or input seed")

    trials, oracles = {}, {}
    pids, extensions = set(), set()
    for sample in report["samples"]:
        rows, query, regime, mode, block = (sample[k] for k in ("fact_rows", "query", "regime", "mode", "block"))
        key = rows, query, regime, mode, block
        _require(type(rows) is int and rows in sizes and query in QUERIES and regime in REGIMES
                 and mode in MODES and type(block) is int and 1 <= block <= blocks, f"unexpected trial {key}")
        _require(key not in trials, f"duplicate trial {key}")
        pid = sample.get("pid")
        _require(type(pid) is int and pid > 0 and pid not in pids, f"missing fresh worker process for {key}")
        pids.add(pid)
        elapsed = sample["elapsed_ms"]
        _require(type(elapsed) in (float, int) and math.isfinite(elapsed) and elapsed > 0,
                 f"invalid timing for {key}")
        seed = first_seed + 2 * (block - 1)
        _require(type(sample["seed"]) is int and sample["seed"] == seed, f"incorrect paired input seed for {key}")
        oracle = sample["oracle"]
        _check_result(oracle, sample["verification"], rows, query, binding)
        _require(oracles.setdefault((rows, seed), oracle) == oracle, f"paired input hashes or oracles differ for {key}")
        if regime == "repeated_fresh":
            _require(sample.get("warm_inputs_disjoint") is True, f"unverified disjoint warm-up inputs for {key}")
            _require(type(sample.get("warm_seed")) is int and sample["warm_seed"] == seed + 1,
                     f"incorrect fresh warm-up seed for {key}")
            warm = sample["warm_oracle"]
            _check_result(warm, sample["warm_verification"], rows, query, binding)
            _require(oracles.setdefault((rows, seed + 1), warm) == warm, f"paired warm-up oracles differ for {key}")
        else:
            _require(not any(k.startswith("warm_") for k in sample), f"first use included a warm-up for {key}")
        if mode == "engine":
            _check_dispatch(sample.get("engine_execution", {}), sample.get("native_counters", {}).get("gpu_dispatches"))
            extension = sample["native_extension_sha256"]
            _require(extension is None or _digest(extension), "invalid native extension fingerprint")
            extensions.add(extension)
            if regime == "repeated_fresh":
                _check_dispatch(sample.get("warm_engine_execution", {}), sample.get("warm_gpu_dispatches"))
        else:
            _require(not {"native_counters", "engine_execution", "warm_engine_execution", "warm_gpu_dispatches",
                          "native_extension_sha256"}
                     .intersection(sample), f"stock trial carried engine instrumentation for {key}")
        trials[key] = elapsed

    _require(len(trials) == len(sizes) * len(QUERIES) * len(REGIMES) * len(MODES) * blocks,
             "incomplete paired size sweep")
    _require(len(extensions) == 1, "engine trials used different native extensions")
    _require(type(report["schedule_seed"]) is int, "invalid schedule seed")
    jobs = schedule(report["sizes"], blocks, report["schedule_seed"], first_seed)
    for sample, job in zip(report["samples"], jobs, strict=True):
        _require(all(sample[k] == value for k, value in job.items()), "trial order differs from the seeded schedule")
    for (_, seed), oracle in oracles.items():
        _check_frozen(oracle, seed, p2, binding)
    for rows in sizes:
        for block in range(blocks):
            seed = first_seed + 2 * block
            _check_fresh(oracles[rows, seed + 1], oracles[rows, seed], seed)

    timings = []
    for rows in sizes:
        for query in QUERIES:
            for regime in REGIMES:
                stock, engine = ([trials[rows, query, regime, mode, b] for b in range(1, blocks + 1)]
                                 for mode in MODES)
                ratios = [s / e for s, e in zip(stock, engine, strict=True)]
                timings.append({"fact_rows": rows, "query": query, "regime": regime, "blocks": blocks,
                                "stock_median_ms": median(stock), "engine_median_ms": median(engine),
                                "median_paired_stock_over_engine": median(ratios),
                                "engine_beats_stock_blocks": sum(r > 1 for r in ratios)})

    crossovers = []
    for query in QUERIES:
        for regime in REGIMES:
            cells = [t for t in timings if t["query"] == query and t["regime"] == regime]
            wins = [t["median_paired_stock_over_engine"] > 1 for t in cells]
            crossovers.append({"query": query, "regime": regime,
                               "first_median_win_rows": next((n for n, win in zip(sizes, wins) if win), None),
                               "sustained_median_win_rows": next((n for i, n in enumerate(sizes) if all(wins[i:])), None)})
    return {"blocks": blocks, "sizes": sizes, "physical_engine_dispatch_verified": True,
            "timings": timings, "crossovers": crossovers}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="raw sweep report (.json or .json.gz)")
    args = parser.parse_args()
    opener = gzip_open if args.report.suffix == ".gz" else open
    try:
        with opener(args.report, "rt") as stream:
            summary = verify(json.load(stream))
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"Report did not verify: {error}\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
