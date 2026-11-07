"""Instrument the prepared query's per-column snapshot phases in separate fresh processes."""
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
from time import perf_counter_ns
from unittest.mock import patch

from bench.polars_relational.baseline import MANIFEST, ROOT, native_counters, source_hashes
from bench.polars_relational.prepared_dimension import child, provenance


def profile(job):
    from bench.polars_relational import fixture

    facts, dim = fixture.make_fact_sequence(job["size"], job["batches"], job["fact_seed"])
    if "metal_arrow" in sys.modules:
        raise RuntimeError("profiling requires a fresh adapter")
    start = perf_counter_ns()
    import metal_arrow.polars as adapter
    from metal_arrow._context import get_context
    from metal_arrow import _residency

    imported = perf_counter_ns()
    get_context()
    initialized = perf_counter_ns()
    handle = adapter.prepare_dimension(dim)
    prepared = perf_counter_ns()
    if Path(adapter.__file__).resolve().parents[1] != Path(os.environ["PYTHONPATH"]):
        raise AssertionError("worker loaded the wrong adapter")

    # Measure the actual adapter loop, including Polars -> Arrow export, C ABI
    # calls, validation and copying. The generator resumes at the end of each
    # column's import. Counters provide an independent check of those boundaries.
    original = adapter._star_handles
    column_samples = []

    def measured(context, resources, columns, **kwargs):
        def timed_columns():
            for col in columns:
                before = native_counters()
                packed_before = _residency.stats.get("direct_snapshot_imports", 0)
                begin = perf_counter_ns()
                yield col
                end = perf_counter_ns()
                after = native_counters()
                column_samples.append({
                    "name": col.name, "ms": (end - begin) / 1e6,
                    "direct_imports": _residency.stats.get("direct_snapshot_imports", 0) - packed_before,
                    **{k: after[k] - before[k] for k in ("native_allocations", "cached_reuses", "input_copy_bytes")},
                })
        return original(context, resources, timed_columns(), **kwargs)

    queries, results = [], []
    with handle, patch.object(adapter, "_star_handles", measured):
        for fact in facts:
            column_samples.clear()
            before = native_counters()
            start_query = perf_counter_ns()
            frame = handle.fused_star_agg(fact)
            returned = perf_counter_ns()
            results.append(frame.sort("region_id", nulls_last=True))
            finished = perf_counter_ns()
            after = native_counters()
            if [s["name"] for s in column_samples] != ["customer_id", "amount"]:
                raise AssertionError("expected one import per fact column")
            for col in column_samples:
                source = fact[col["name"]]
                chunks = [source] if col["direct_imports"] else source.get_chunks()
                payload = sum(len(chunk) * 8 + ((len(chunk) + 7) // 8 if chunk.null_count() else 0) for chunk in chunks)
                if col["input_copy_bytes"] != payload:
                    raise AssertionError("fact snapshot boundaries missed a copy")
            import_ms = sum(s["ms"] for s in column_samples)
            queries.append({
                "columns": list(column_samples), "fact_import_ms": import_ms,
                "other_fused_ms": (returned - start_query) / 1e6 - import_ms,
                "sort_ms": (finished - returned) / 1e6, "total_query_ms": (finished - start_query) / 1e6,
                "native_counters": {k: after[k] - before[k] for k in after},
            })
    fixture.assert_disjoint_facts(facts)
    for result, rows, query in zip(results, job["expected_rows"], queries, strict=True):
        oracle = fixture.Oracle({}, list(map(tuple, rows)), [], "")
        query["verified_star_sha256"] = oracle.verify("star", result)["output_sha256"]
    return {"adapter_import_ms": (imported - start) / 1e6, "context_ms": (initialized - imported) / 1e6,
            "dimension_ms": (prepared - initialized) / 1e6, "dimension_copy_bytes": handle.copied_bytes,
            "queries": queries}


def run(args):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("POLARS_", "MA_"))}
    env.update(POLARS_MAX_THREADS=str(args.threads), PYTHONNOUSERSITE="1")
    env.pop("PYTHONPATH", None)
    builds = {name: (Path(tree).resolve(strict=True), Path(lib).resolve(strict=True)) for name, tree, lib in args.build}
    if len(builds) != len(args.build):
        raise ValueError("duplicate build name")
    pythons, versions = {}, {}
    for exe in args.python:
        python = os.path.abspath(exe)
        metadata = child(python, env, "--environment")
        version = metadata["polars"]
        if version in pythons or metadata["threads"] != args.threads:
            raise ValueError("duplicate Polars version or incorrect thread count")
        pythons[version], versions[version] = python, metadata
        for tree, _ in builds.values():
            subprocess.run([python, "-m", "compileall", "-q", "-f", "--invalidation-mode", "timestamp",
                            str(tree / "python/metal_arrow")], env=env, check=True)

    source = source_hashes(json.loads(MANIFEST.read_text()))
    for path in (Path(__file__), Path(__file__).with_name("prepared_dimension.py")):
        source[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    report = {"utc_start": datetime.now(timezone.utc).isoformat(), "platform": platform.platform(), "threads": args.threads, "batches": args.batches,
              "blocks": args.blocks, "fact_seed": args.fact_seed, "schedule_seed": args.seed,
              "versions": versions, "builds": {k: provenance(*v) for k, v in builds.items()},
              "source_sha256": source, "samples": []}
    oracle = {size: child(next(iter(pythons.values())), env, "--oracle",
                          {"size": size, "batches": args.batches, "fact_seed": args.fact_seed}) for size in args.sizes}
    report["oracle_star_sha256"] = {size: [record["output_sha256"]["star"] for record in bank]
                                    for size, bank in oracle.items()}
    rng = random.Random(args.seed)
    for block in range(1, args.blocks + 1):
        jobs = list(itertools.product(args.sizes, pythons, builds))
        rng.shuffle(jobs)
        for size, version, build in jobs:
            tree, lib = builds[build]
            job = {"size": size, "batches": args.batches, "fact_seed": args.fact_seed,
                   "expected_rows": [record["star_rows"] for record in oracle[size]]}
            proc = subprocess.run([pythons[version], "-B", "-m", "bench.polars_relational.snapshot_profile", "--worker"],
                                  env={**env, "PYTHONPATH": str(tree / "python"), "MA_LIBRARY": str(lib)},
                                  cwd=ROOT, input=json.dumps(job), text=True, capture_output=True)
            if proc.returncode:
                raise RuntimeError(proc.stderr)
            report["samples"].append({"block": block, "size": size, "version": version, "build": build,
                                      **json.loads(proc.stdout)})
        print(f"Profiled block {block}/{args.blocks}", file=sys.stderr, flush=True)
    report["utc_end"] = datetime.now(timezone.utc).isoformat()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(report, indent=2) + "\n").encode()
    args.out.write_bytes(gzip.compress(data, mtime=0) if args.out.suffix == ".gz" else data)


def main():
    if sys.argv[1:] == ["--worker"]:
        print(json.dumps(profile(json.load(sys.stdin))))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", required=True, action="append")
    parser.add_argument("--build", required=True, nargs=3, action="append", metavar=("NAME", "TREE", "LIBRARY"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--sizes", nargs="+", choices=("1M", "16M", "smoke"), default=["1M", "16M"])
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--fact-seed", type=int, default=20261108)
    parser.add_argument("--seed", type=int, default=20261113)
    args = parser.parse_args()
    if min(args.batches, args.blocks, args.threads) < 1:
        parser.error("batches, blocks and threads must be positive")
    run(args)


if __name__ == "__main__":
    main()
