"""Time stock Polars, the direct fused call and MetalEngine on identical star queries."""
import argparse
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
import subprocess
import sys
from time import perf_counter_ns

from bench.pandas_dropin.p2 import process_memory

ROOT = Path(__file__).resolve().parents[2]
MODULE = "bench.polars_relational.baseline"
MANIFEST = ROOT / "bench/workloads/polars-relational-star.json"
MODES = ("lazy", "fused", "engine")
REGIMES = ("first", "repeated")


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


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_hashes(paths):
    return {str(path.relative_to(ROOT)): digest(path) for path in sorted(paths)}


def provenance(library, manifest):
    benchmark = [Path(__file__), Path(__file__).with_name("fixture.py"), Path(__file__).with_name("queries.py"),
                 ROOT / "bench/pandas_dropin/p2.py", MANIFEST, MANIFEST.with_name(manifest["input_manifest"])]
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    engine = {"git_head": head, "library_sha256": digest(library),
              "adapter_sha256": source_hashes((ROOT / "python/metal_arrow").rglob("*.py"))}
    archive = library.with_name("metal_arrow_pipelines.metalarc")
    if archive.is_file():
        engine["pipeline_archive"] = {"file": archive.name, "size_bytes": archive.stat().st_size,
                                      "sha256": digest(archive)}
    return {"git_head": head, "library_sha256": engine["library_sha256"],
            "source_sha256": source_hashes(benchmark), "engine_provenance": engine}


def gpu_inventory():
    if platform.system() != "Darwin":
        return []
    proc = subprocess.run(["/usr/sbin/system_profiler", "SPDisplaysDataType", "-json"],
                          capture_output=True, text=True, check=True)
    return [{"model": gpu.get("sppci_model"), "cores": gpu.get("sppci_cores")}
            for gpu in json.loads(proc.stdout).get("SPDisplaysDataType", [])]


def worker(job):
    from bench.polars_relational import fixture, queries

    start = perf_counter_ns()
    fact, dim = fixture.make_frames(job["size"])
    prepare_ms = (perf_counter_ns() - start) / 1e6
    mode = job["mode"]
    workload = job.get("workload", "star")
    engine = None

    def query():
        nonlocal engine
        if mode == "fused":
            from metal_arrow.polars import fused_star_agg
            return fused_star_agg(fact, dim).sort("region_id", nulls_last=True)
        if mode == "engine":
            if engine is None:
                from metal_arrow.polars import MetalEngine
                engine = MetalEngine()
            return queries.lazy_query(fact, dim, workload).collect(engine=engine)
        return queries.run_stock(fact, dim, workload, "lazy")

    if "metal_arrow" in sys.modules:
        raise RuntimeError("adapter loaded before the first query")
    counters_before = {}
    if job["regime"] == "repeated":
        query()  # Discard before timing. Reuse the same frames and engine.
        if engine is not None and engine.last_execution["backend"] != "metal":
            raise RuntimeError(f"warm-up used {engine.last_execution}")
        if mode != "lazy":
            from metal_arrow._context import get_context
            counters_before = get_context().counters()

    memory_before = process_memory()
    start = perf_counter_ns()
    result = query()
    elapsed_ms = (perf_counter_ns() - start) / 1e6
    sample = {"prepare_ms": prepare_ms, "elapsed_ms": elapsed_ms, "memory_before": memory_before,
              "memory_through_result": process_memory(), "output_bytes": result.estimated_size()}

    if mode == "lazy":
        if "metal_arrow" in sys.modules:
            raise RuntimeError("stock query imported the Metal adapter")
    else:
        from metal_arrow._context import get_context
        context = get_context()
        if Path(context.lib._name).resolve() != Path(os.environ["MA_LIBRARY"]):
            raise RuntimeError("timed query loaded a different native library")
        counters = {k: n - counters_before.get(k, 0) for k, n in context.counters().items()}
        if counters["gpu_dispatches"] < 1:
            raise AssertionError(f"{mode} made no timed GPU dispatch")
        sample["native_counters"] = counters
        bridge = context._native
        sample["native_extension_sha256"] = digest(Path(bridge.raw.__file__)) if bridge else None
        if engine is not None:
            if engine.last_execution["backend"] != "metal":
                raise AssertionError(f"engine delegated: {engine.last_execution}")
            sample["engine_execution"] = engine.last_execution

    oracle = fixture.build_oracle(job["size"], fact, dim)
    sample["verification"] = oracle.verify(workload, result)
    return {"sample": sample, "oracle": oracle.summary()}


def child(action, env, job=None):
    proc = subprocess.run([sys.executable, "-B", "-m", MODULE, action], cwd=ROOT, env=env,
                          input=json.dumps(job), capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError(f"{action} failed for {job}\n{proc.stderr}")
    return json.loads(proc.stdout)


def benchmark(args, manifest):
    library = args.library.resolve(strict=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("POLARS_", "MA_"))}
    env.update(POLARS_MAX_THREADS=str(args.threads), MA_LIBRARY=str(library), PYTHONPATH=str(ROOT / "python"))
    info = child("--environment", env)
    version = info["polars"]
    if info["threads"] != args.threads or version != "1.44.2":
        raise RuntimeError(f"benchmark requires Polars 1.44.2 and {args.threads} threads, got {info}")

    identity = provenance(library, manifest)
    report = {"workload": manifest["id"], "revision": manifest["revision"], "query": args.workloads, "size": args.size,
              "host": platform.machine(), "platform": platform.platform(), "macos": platform.mac_ver()[0],
              "utc_start": datetime.now(timezone.utc).isoformat(), "versions": {version: info},
              **identity, "gpu_inventory": gpu_inventory(), "schedule_seed": args.seed,
              "requested_star_blocks": args.blocks, "samples": []}
    rng = random.Random(args.seed)
    for block in range(1, args.blocks + 1):
        schedule = list(itertools.product(args.modes, REGIMES))
        rng.shuffle(schedule)
        for mode, regime in schedule:
            job = {"size": args.size, "mode": mode, "regime": regime, "workload": args.workloads}
            result = child("--worker", env, job)
            if report.setdefault("oracle", result["oracle"]) != result["oracle"]:
                raise AssertionError("input or oracle changed between workers")
            report["samples"].append({"block": block, "version": version, "workload": args.workloads,
                                      "mode": mode, "regime": regime, **result["sample"]})
        print(f"Block {block}/{args.blocks} verified ({len(report['samples'])} samples)",
              file=sys.stderr, flush=True)
    report["utc_end"] = datetime.now(timezone.utc).isoformat()
    if identity != provenance(library, manifest):
        raise RuntimeError("benchmark sources, engine, native library or pipeline archive changed during timing")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(report, indent=2) + "\n").encode()
    args.out.write_bytes(gzip.compress(data, mtime=0) if args.out.suffix == ".gz" else data)


def main():
    if sys.argv[1:] == ["--worker"]:
        print(json.dumps(worker(json.load(sys.stdin))))
        return
    if sys.argv[1:] == ["--environment"]:
        print(json.dumps(environment()))
        return
    manifest = json.loads(MANIFEST.read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workloads", choices=("star", "revenue", "orders_revenue"), default="star")
    parser.add_argument("--modes", nargs="+", choices=MODES)
    parser.add_argument("--size", choices=manifest["input_cases"], default="16M")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261106)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.modes is None:
        args.modes = MODES if args.workloads == "star" else ("lazy", "engine")
    if args.workloads != "star" and "fused" in args.modes:
        parser.error("the direct four-column fused call is available for --workloads star")
    if min(args.blocks, args.threads) < 1 or len(set(args.modes)) != len(args.modes):
        parser.error("thread and block counts must be positive and modes unique")
    benchmark(args, manifest)


if __name__ == "__main__":
    main()
