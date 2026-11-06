"""Compare stock Polars, materialized native operations and a fused star query."""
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


def native_query(fact, dim, workload, mode, mark=None):
    import polars as pl
    import metal_arrow.polars as adapter

    if mode == "fused":
        totals = adapter.fused_star_agg(fact, dim)
        if mark:
            mark("fused")
        result = totals.sort("region_id", nulls_last=True)
        if mark:
            mark("sort")
        return result

    route = "gpu" if mode == "gpu-stock-group" else mode
    if workload == "star":
        selected = adapter.filter_where(fact, "amount", ">", 0, execution=route)
    else:
        # The existing enriched-table comparison uses the stock eager filter.
        selected = fact.filter(pl.col("amount") > 0)
    if mark:
        mark("filter")
    enriched = adapter.join(selected, dim, on="customer_id", how="left", execution=route)
    if mark:
        mark("left_join")
    if workload == "enriched":
        return enriched

    if mode == "gpu-stock-group":
        from bench.polars_relational.queries import aggregate_star
        totals = aggregate_star(enriched)
    else:
        totals = adapter.group_agg(enriched, by=["region_id"], aggs=[
            adapter.Aggregate("len", alias="rows"),
            adapter.Aggregate("count", "amount", alias="valid"),
            adapter.Aggregate("sum", "amount", alias="revenue"),
        ], execution=route)
    if mark:
        mark("group")
    result = totals.sort("region_id", nulls_last=True)
    if mark:
        mark("sort")
    return result


def native_replay(fact, dim, workload, mode):
    # Measure actual import bytes even for filter_where, which imports directly
    # rather than through the residency cache. Instrument only the separate replay.
    from unittest.mock import patch
    from metal_arrow._context import get_context

    ctx = get_context()
    original_import = ctx.import_chunked
    copied = 0
    import_ns = 0

    def measured_import(*args, **kwargs):
        nonlocal copied, import_ns
        begin = perf_counter_ns()
        handle, size = original_import(*args, **kwargs)
        import_ns += perf_counter_ns() - begin
        copied += size
        return handle, size

    times, copies, imports, dispatches = {}, {}, {}, {}
    previous = ctx.counters()["gpu_dispatches"]

    def mark(stage):
        nonlocal copied, import_ns, previous, start
        end = perf_counter_ns()
        current = ctx.counters()["gpu_dispatches"]
        times[stage] = (end - start) / 1e6
        copies[stage] = copied
        imports[stage] = import_ns / 1e6
        dispatches[stage] = current - previous
        copied = 0
        import_ns = 0
        previous = current
        start = perf_counter_ns()

    with patch.object(ctx, "import_chunked", measured_import):
        start = perf_counter_ns()
        result = native_query(fact, dim, workload, mode, mark)
    return result, {"eager_replay_ms": times, "stage_input_copy_bytes": copies,
                    "stage_import_ms": imports, "stage_gpu_dispatches": dispatches}


def native_counters():
    from metal_arrow import _residency
    from metal_arrow._context import get_context

    return {**get_context().counters(), "input_copy_bytes": _residency.stats["imported_bytes"]}


def fused_first_use_profile(size):
    from bench.polars_relational import fixture

    fact, dim = fixture.make_frames(size)
    if "metal_arrow" in sys.modules:
        raise RuntimeError("first-use profile requires a fresh adapter")
    start = perf_counter_ns()
    import metal_arrow.polars
    from metal_arrow._context import get_context
    imported = perf_counter_ns()
    get_context()
    initialized = perf_counter_ns()
    result, stages = native_replay(fact, dim, "star", "fused")
    verification = fixture.build_oracle(size, fact, dim).verify("star", result)
    return {"adapter_import_ms": (imported - start) / 1e6, "context_ms": (initialized - imported) / 1e6,
            **stages, "verification": verification}


def worker(job):
    from bench.polars_relational import fixture, queries

    start = perf_counter_ns()
    fact, dim = fixture.make_frames(job["size"])
    prepare_ms = (perf_counter_ns() - start) / 1e6
    workload, mode = job["workload"], job["mode"]
    native = mode in ("cpu", "gpu", "gpu-stock-group", "fused")

    def query():
        if native:
            return native_query(fact, dim, workload, mode)
        return queries.run_stock(fact, dim, workload, mode)

    counters_before = {}
    if native and "metal_arrow" in sys.modules:
        raise RuntimeError("adapter imported before the first query")
    if job["regime"] == "repeated":
        query()  # discard before timing
        if native:
            counters_before = native_counters()

    before = process_memory()
    start = perf_counter_ns()
    result = query()
    elapsed_ms = (perf_counter_ns() - start) / 1e6
    through_result = process_memory()
    counters = {}
    if native:
        counters = {k: n - counters_before.get(k, 0) for k, n in native_counters().items()}
        if workload == "star":
            # This counter covers join/group imports through _residency. The
            # replay reports bytes for every stage, including the native filter.
            counters["residency_input_copy_bytes"] = counters.pop("input_copy_bytes")
        if bool(counters["gpu_dispatches"]) != (mode != "cpu"):
            raise AssertionError(f"{mode} dispatch mismatch: {counters}")
        if not (counters["native_allocations"] or counters["cached_reuses"]):
            raise AssertionError("native query returned without native allocations or buffer reuse")

    oracle = fixture.build_oracle(job["size"], fact, dim)
    verification = oracle.verify(workload, result)
    output_bytes = result.estimated_size()
    del result
    sample = {"elapsed_ms": elapsed_ms, "prepare_ms": prepare_ms, "memory_before": before,
              "memory_through_result": through_result, "output_bytes": output_bytes, "verification": verification}
    if native:
        sample["native_counters"] = counters

    if job["diagnostic"]:
        if native:
            replay, diagnostics = native_replay(fact, dim, workload, mode)
            sample.update(diagnostics)
            if mode == "fused" and diagnostics["stage_gpu_dispatches"]["fused"] < 1:
                raise AssertionError("fused query returned without a GPU dispatch")
            if workload == "star" and mode != "fused":
                if bool(diagnostics["stage_gpu_dispatches"]["group"]) != (mode == "gpu"):
                    raise AssertionError("group stage used an unexpected execution route")
        elif mode == "eager":
            replay, stages = queries.eager_phases(fact, dim, workload)
            sample["eager_replay_ms"] = stages
        else:
            plan = queries.lazy_query(fact, dim, workload)
            sample["optimized_plan"] = plan.explain(optimized=True)
            replay, nodes = plan.profile()
            sample["lazy_profile_us"] = nodes.to_dicts()
        oracle.verify(workload, replay)
    if not native and "metal_arrow" in sys.modules:
        raise RuntimeError("stock process imported the Metal adapter")
    return {"sample": sample, "oracle": oracle.summary()}


def child(python, env, action, job=None, root=ROOT):
    proc = subprocess.run([python, "-B", "-m", MODULE, action], cwd=root, env=env,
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
    env = {key: value for key, value in os.environ.items() if not key.startswith("POLARS_")}
    env["POLARS_MAX_THREADS"] = str(args.threads)
    if args.library:
        env["MA_LIBRARY"] = str(args.library.resolve(strict=True))
        env["PYTHONPATH"] = str(ROOT / "python")
    runtimes = {}
    versions = {}
    for python in args.python or [sys.executable]:
        # Keep the venv's interpreter path (resolving its symlink would discard the venv).
        python = os.path.abspath(python) if os.path.dirname(python) else python
        info = child(python, env, "--environment")
        version = info["polars"]
        if version in runtimes:
            raise ValueError(f"duplicate Polars version {version}")
        if info["threads"] != args.threads:
            raise ValueError(f"requested {args.threads} Polars threads, observed {info['threads']}")
        runtimes[version] = python
        versions[version] = info

    jobs = list(itertools.product(runtimes, args.workloads, args.modes, ("first", "repeated")))
    rng = random.Random(args.seed)
    report = {"workload": manifest["id"], "revision": manifest["revision"], "size": args.size,
              "host": args.host, "platform": platform.platform(), "macos": platform.mac_ver()[0],
              "utc_start": datetime.now(timezone.utc).isoformat(), "versions": versions,
              "git_head": subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip(),
              "source_sha256": source_hashes(manifest), "schedule_seed": args.seed, "samples": []}
    if args.library:
        report["library_sha256"] = hashlib.sha256(args.library.read_bytes()).hexdigest()
    if args.reference_tree:
        reference = args.reference_tree.resolve(strict=True)
        reference_env = {**env, "MA_LIBRARY": str(args.reference_library.resolve(strict=True)),
                         "PYTHONPATH": str(reference / "python")}
        report["gpu_reference"] = {
            "git_head": subprocess.check_output(["git", "-C", reference, "rev-parse", "HEAD"], text=True).strip(),
            "library_sha256": hashlib.sha256(args.reference_library.read_bytes()).hexdigest(),
            "runner_sha256": hashlib.sha256((reference / "bench/polars_relational/baseline.py").read_bytes()).hexdigest(),
        }
    blocks = {q: args.blocks if q == "star" else args.companion_blocks for q in args.workloads}
    for block in range(max(blocks.values())):
        scheduled = [j for j in jobs if block < blocks[j[1]]]
        rng.shuffle(scheduled)
        for version, workload, mode, regime in scheduled:
            job = {"size": args.size, "workload": workload, "mode": mode, "regime": regime,
                   "diagnostic": regime == "first" and block < 3}
            if mode == "gpu" and args.reference_tree:
                result = child(runtimes[version], reference_env, "--worker", job, root=reference)
            else:
                result = child(runtimes[version], env, "--worker", job)
            if report.setdefault("oracle", result["oracle"]) != result["oracle"]:
                raise AssertionError("input or oracle changed between workers")
            report["samples"].append({"block": block + 1, "version": version, "workload": workload,
                                      "mode": mode, "regime": regime, **result["sample"]})
        print(f"Block {block + 1}/{max(blocks.values())} verified ({len(report['samples'])} samples)",
              file=sys.stderr, flush=True)
    report["summary"] = summarize(report["samples"])
    if "fused" in args.modes:
        # Keep instrumentation and its extra imports out of all primary measurements.
        report["fused_first_use_profiles"] = [
            {"version": version, **child(python, env, "--profile-fused-first", args.size)}
            for _ in range(min(args.blocks, 3)) for version, python in runtimes.items()
        ]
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
    if sys.argv[1:] == ["--profile-fused-first"]:
        print(json.dumps(fused_first_use_profile(json.load(sys.stdin))))
        return
    manifest = json.loads(MANIFEST.read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", action="append", help="Python with stock Polars installed (repeat for each version)")
    parser.add_argument("--size", choices=manifest["input_cases"], default="smoke")
    parser.add_argument("--workloads", nargs="+", choices=manifest["queries"], default=list(manifest["queries"]))
    parser.add_argument("--modes", nargs="+", choices=("lazy", "eager", "cpu", "gpu", "gpu-stock-group", "fused"),
                        default=["lazy", "eager"], help="fused runs the filter, join and aggregates in one native call")
    parser.add_argument("--library", type=Path, help="built native library for cpu/gpu comparison")
    parser.add_argument("--reference-tree", type=Path, help="run the materialized gpu arm from this checkout")
    parser.add_argument("--reference-library", type=Path, help="native library built from the reference checkout")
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
    if len(set(args.modes)) != len(args.modes):
        parser.error("modes must be unique")
    if bool(args.reference_tree) != bool(args.reference_library) or (args.reference_tree and "gpu" not in args.modes):
        parser.error("a reference comparison requires --reference-tree, --reference-library and the gpu mode")
    if set(args.modes) & {"cpu", "gpu", "gpu-stock-group", "fused"}:
        if not args.library or "drop_null" in args.workloads:
            parser.error("native modes require --library and the star or enriched workload")
        if set(args.modes) & {"fused", "gpu-stock-group"} and args.workloads != ["star"]:
            parser.error("fused and gpu-stock-group require --workloads star")
    benchmark(args, manifest)


if __name__ == "__main__":
    main()
