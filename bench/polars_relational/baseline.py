"""Benchmark the stock Polars star query from existing frames, in isolated processes."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.metadata
import itertools
import json
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
from time import perf_counter_ns

from bench.pandas_dropin.p2 import process_memory

ROOT = Path(__file__).resolve().parents[2]
MODULE = "bench.polars_relational.baseline"
MANIFEST = ROOT / "bench/workloads/polars-relational-star.json"


def environment():
    import numpy as np
    import polars as pl
    import pyarrow as pa

    wheels = {}
    for dist in importlib.metadata.distributions():
        name = dist.metadata["Name"]
        if name in ("numpy", "pyarrow", "polars") or name.startswith("polars-runtime-"):
            record = dist.read_text("RECORD")
            wheels[name] = {"version": dist.version,
                            "record_sha256": hashlib.sha256(record.encode()).hexdigest() if record else None}
    return {"python": platform.python_version(), "polars": pl.__version__, "numpy": np.__version__,
            "pyarrow": pa.__version__, "index_type": str(pl.get_index_type()), "threads": pl.thread_pool_size(),
            "wheels": wheels}


def worker(job):
    from bench.polars_relational import fixture, queries

    start = perf_counter_ns()
    fact, dim = fixture.make_frames(job["size"])
    prepare_ms = (perf_counter_ns() - start) / 1e6
    workload, mode = job["workload"], job["mode"]
    if job["regime"] == "repeated":
        queries.run_stock(fact, dim, workload, mode)  # discard before timing

    before = process_memory()
    start = perf_counter_ns()
    result = queries.run_stock(fact, dim, workload, mode)
    elapsed_ms = (perf_counter_ns() - start) / 1e6
    through_result = process_memory()

    oracle = fixture.build_oracle(job["size"], fact, dim)
    verification = oracle.verify(workload, result)
    output_bytes = result.estimated_size()
    del result
    sample = {"elapsed_ms": elapsed_ms, "prepare_ms": prepare_ms, "memory_before": before,
              "memory_through_result": through_result, "output_bytes": output_bytes, "verification": verification}

    if job["diagnostic"]:
        if mode == "eager":
            replay, stages = queries.eager_phases(fact, dim, workload)
            sample["eager_replay_ms"] = stages
        else:
            plan = queries.lazy_query(fact, dim, workload)
            sample["optimized_plan"] = plan.explain(optimized=True)
            replay, nodes = plan.profile()
            sample["lazy_profile_us"] = nodes.to_dicts()
        oracle.verify(workload, replay)
    if "metal_arrow" in sys.modules:
        raise RuntimeError("stock process imported the Metal adapter")
    return {"sample": sample, "oracle": oracle.summary()}


def child(python, env, action, job=None):
    proc = subprocess.run([python, "-B", "-m", MODULE, action], cwd=ROOT, env=env,
                          input=json.dumps(job), capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError(f"{python} {action} failed for {job}\n{proc.stderr}")
    return json.loads(proc.stdout)


def source_hashes(manifest):
    paths = [Path(__file__), Path(__file__).with_name("fixture.py"), Path(__file__).with_name("queries.py"),
             ROOT / "bench/pandas_dropin/p2.py", MANIFEST, MANIFEST.with_name(manifest["input_manifest"])]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def summarize(samples):
    cells = defaultdict(list)
    for sample in samples:
        key = tuple(sample[k] for k in ("version", "workload", "mode", "regime"))
        cells[key].append(sample)
    summary = []
    for (version, workload, mode, regime), rows in sorted(cells.items()):
        peaks = [r["memory_through_result"] for r in rows]
        summary.append({"version": version, "workload": workload, "mode": mode, "regime": regime,
                        "blocks": len(rows), "median_ms": statistics.median(r["elapsed_ms"] for r in rows),
                        "max_peak_rss_bytes": max(p["lifetime_peak_rss_bytes"] for p in peaks),
                        "max_peak_footprint_bytes": max((p["lifetime_peak_footprint_bytes"] for p in peaks
                                                        if "lifetime_peak_footprint_bytes" in p), default=None)})
    return summary


def benchmark(args, manifest):
    env = dict(os.environ, POLARS_MAX_THREADS=str(args.threads))
    runtimes = {}
    versions = {}
    for python in args.python or [sys.executable]:
        info = child(python, env, "--environment")
        version = info["polars"]
        if version in runtimes:
            raise ValueError(f"duplicate Polars version {version}")
        if info["threads"] != args.threads:
            raise ValueError(f"requested {args.threads} Polars threads, observed {info['threads']}")
        runtimes[version] = python
        versions[version] = info

    jobs = list(itertools.product(runtimes, args.workloads, ("lazy", "eager"), ("first", "repeated")))
    rng = random.Random(args.seed)
    report = {"workload": manifest["id"], "revision": manifest["revision"], "size": args.size,
              "host": args.host, "platform": platform.platform(), "macos": platform.mac_ver()[0],
              "utc_start": datetime.now(timezone.utc).isoformat(), "versions": versions,
              "git_head": subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip(),
              "source_sha256": source_hashes(manifest), "schedule_seed": args.seed, "samples": []}
    blocks = {q: args.blocks if q == "star" else args.companion_blocks for q in args.workloads}
    for block in range(max(blocks.values())):
        scheduled = [j for j in jobs if block < blocks[j[1]]]
        rng.shuffle(scheduled)
        for version, workload, mode, regime in scheduled:
            job = {"size": args.size, "workload": workload, "mode": mode, "regime": regime,
                   "diagnostic": regime == "first" and block < 3}
            result = child(runtimes[version], env, "--worker", job)
            if report.setdefault("oracle", result["oracle"]) != result["oracle"]:
                raise AssertionError("input or oracle changed between workers")
            report["samples"].append({"block": block + 1, "version": version, "workload": workload,
                                      "mode": mode, "regime": regime, **result["sample"]})
        print(f"Block {block + 1}/{max(blocks.values())} verified ({len(report['samples'])} samples)",
              file=sys.stderr, flush=True)
    report["summary"] = summarize(report["samples"])
    report["utc_end"] = datetime.now(timezone.utc).isoformat()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(report, indent=2) + "\n").encode()
    if args.out.suffix == ".gz":
        data = gzip.compress(data, mtime=0)
    args.out.write_bytes(data)


def main():
    if sys.argv[1:] == ["--worker"]:
        print(json.dumps(worker(json.load(sys.stdin))))
        return
    if sys.argv[1:] == ["--environment"]:
        print(json.dumps(environment()))
        return
    manifest = json.loads(MANIFEST.read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", action="append", help="Python with stock Polars installed (repeat for each version)")
    parser.add_argument("--size", choices=manifest["input_cases"], default="smoke")
    parser.add_argument("--workloads", nargs="+", choices=manifest["queries"], default=list(manifest["queries"]))
    parser.add_argument("--blocks", type=int, default=5, help="independent process blocks for the star query")
    parser.add_argument("--companion-blocks", type=int, help="blocks for the other workloads (default: --blocks)")
    parser.add_argument("--seed", type=int, default=20261106)
    parser.add_argument("--threads", type=int, default=16, help="Polars threads per process")
    parser.add_argument("--host", default=platform.machine(), help="host label for the report")
    parser.add_argument("--out", type=Path, required=True, help="raw JSON or .json.gz")
    args = parser.parse_args()
    if args.companion_blocks is None:
        args.companion_blocks = args.blocks
    if min(args.blocks, args.companion_blocks, args.threads) < 1 or len(set(args.workloads)) != len(args.workloads):
        parser.error("thread and block counts must be positive and workloads unique")
    benchmark(args, manifest)


if __name__ == "__main__":
    main()
