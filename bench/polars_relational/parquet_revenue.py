"""Time ordinary local Parquet scans through materialized sorted revenue results on Polars and Metal."""
import argparse
from datetime import datetime, timezone
import gzip
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter_ns

from bench.polars_relational import baseline, revenue_sweep
from bench.polars_relational.parquet_revenue_fixture import row_digest

MODULE = "bench.polars_relational.parquet_revenue"
CACHE_POLICY = "Sequentially read and hash both input files immediately before each fresh worker. For repeated trials, read the warm-up pair first and the timed pair last. OS page caches are shared, neither flushed nor pinned."


def scan_query(directory, dataset, query):
    import polars as pl
    from bench.polars_relational.queries import lazy_query

    fact = pl.scan_parquet(directory / dataset["fact"]["file"])
    dimension = pl.scan_parquet(directory / dataset["dimension"]["file"])
    return lazy_query(fact, dimension, query)


def expected_rows(oracle, query):
    if query == "orders_revenue":
        return oracle["ordered_groups"]
    return [[region, revenue] for region, _, revenue in oracle["ordered_groups"]]


def verify_frame(result, oracle, query):
    import polars as pl

    columns = [("region_id", pl.Int64)]
    if query == "orders_revenue":
        columns.append(("orders", pl.UInt32))
    columns.append(("revenue", pl.Int64))
    rows = [list(row) for row in result.iter_rows()]
    actual = row_digest(rows)
    if (list(result.schema.items()) != columns or rows != expected_rows(oracle, query)
            or actual != oracle["output_sha256"][query]):
        raise AssertionError(f"{query}: ordered output, dtypes or column names differ from the NumPy oracle")
    return {"rows": len(rows), "output_sha256": actual,
            "schema": [{"name": name, "dtype": str(dtype)} for name, dtype in columns]}


def worker(directory, job):
    from bench.polars_relational import queries  # Load Polars and the query helper before measuring either arm.

    manifest = json.loads((directory / "manifest.json").read_text())
    engine = None
    metal = job["mode"] == "engine"
    if "metal_arrow" in sys.modules:
        raise RuntimeError("adapter imported before first query")

    def collect(dataset):
        nonlocal engine
        if metal and engine is None:
            from metal_arrow.polars import MetalEngine
            engine = MetalEngine()
        query = scan_query(directory, dataset, job["query"])
        return query.collect(engine=engine) if metal else query.collect()

    sample = {**job, "pid": os.getpid()}
    before = {}
    if job["regime"] == "repeated_fresh":
        warm_set = manifest["datasets"][str(job["warm_seed"])]
        warm_result = collect(warm_set)
        sample["warm_verification"] = verify_frame(warm_result, warm_set["oracle"], job["query"])
        del warm_result
        if metal:
            from metal_arrow._context import get_context
            before = get_context().counters()
            sample["warm_engine_execution"] = dict(engine.last_execution)
            sample["warm_gpu_dispatches"] = before["gpu_dispatches"]
            if engine.last_execution["backend"] != "metal" or before["gpu_dispatches"] < 1:
                raise AssertionError(f"warm query did not execute on Metal: {engine.last_execution}")

    dataset = manifest["datasets"][str(job["seed"])]
    start = perf_counter_ns()
    result = collect(dataset)
    sample["elapsed_ms"] = (perf_counter_ns() - start) / 1e6
    if metal:
        from metal_arrow._context import get_context
        context = get_context()
        if Path(context.lib._name).resolve() != Path(os.environ["MA_LIBRARY"]):
            raise AssertionError("engine used an unexpected native library")
        sample["engine_execution"] = dict(engine.last_execution)
        sample["native_counters"] = {k: value - before.get(k, 0) for k, value in context.counters().items()}
        if engine.last_execution["backend"] != "metal" or sample["native_counters"]["gpu_dispatches"] < 1:
            raise AssertionError(f"timed query did not execute on Metal: {engine.last_execution}")
        bridge = context._native
        sample["native_extension_sha256"] = baseline.digest(Path(bridge.raw.__file__)) if bridge else None
    elif "metal_arrow" in sys.modules:
        raise RuntimeError("stock process imported the Metal adapter")
    sample["verification"] = verify_frame(result, dataset["oracle"], job["query"])
    return sample


def pre_read(directory, dataset):
    receipt = {}
    for role in ("fact", "dimension"):
        table = dataset[role]
        receipt[role] = baseline.digest(directory / table["file"])
        if receipt[role] != table["sha256"]:
            raise AssertionError(f"Parquet fixture changed: {table['file']}")
    return receipt


def provenance(library):
    identity = revenue_sweep.provenance(library)
    identity["source_sha256"].update(baseline.source_hashes(
        [Path(__file__), Path(__file__).with_name("parquet_revenue_fixture.py")]))
    return identity


def benchmark_environment(library, threads):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("MA_", "POLARS_"))}
    env.update(POLARS_MAX_THREADS=str(threads), MA_LIBRARY=str(library),
               PYTHONPATH=str(baseline.ROOT / "python"))
    info = baseline.child("--environment", env)
    if info["polars"] != "1.44.2" or info["threads"] != threads:
        raise RuntimeError(f"expected Polars 1.44.2 with {threads} threads, got {info}")
    return env, info


def timed_trial(directory, fixture, job, env):
    receipts = {}
    if "warm_seed" in job:
        receipts["warm"] = pre_read(directory, fixture["datasets"][str(job["warm_seed"])])
    receipts["timed"] = pre_read(directory, fixture["datasets"][str(job["seed"])])
    proc = subprocess.run([sys.executable, "-B", "-m", MODULE, "--worker", str(directory)],
                          input=json.dumps(job), text=True, cwd=baseline.ROOT, env=env, capture_output=True)
    if proc.returncode:
        raise RuntimeError(f"worker failed for {job}\n{proc.stderr}")
    return {**json.loads(proc.stdout), "pre_read_sha256": receipts}


def write_report(path, report):
    payload = (json.dumps(report, indent=2) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(payload, mtime=0) if path.suffix == ".gz" else payload)


def benchmark(args):
    directory, library = args.directory.resolve(strict=True), args.library.resolve(strict=True)
    manifest_path = directory / "manifest.json"
    manifest_hash = baseline.digest(manifest_path)
    fixture = json.loads(manifest_path.read_text())
    env, info = benchmark_environment(library, args.threads)

    identity = provenance(library)
    report = {"workload": "polars-parquet-revenue", "revision": 1, "fixture": fixture,
              "fixture_manifest_sha256": manifest_hash, "schedule_seed": args.seed, "cache_policy": CACHE_POLICY,
              "versions": {"1.44.2": info}, "host": platform.machine(), "macos": platform.mac_ver()[0],
              "gpu_inventory": baseline.gpu_inventory(), **identity, "utc_start": datetime.now(timezone.utc).isoformat(),
              "samples": []}
    for job in revenue_sweep.schedule([fixture["fact_rows"]], fixture["blocks"], args.seed, fixture["input_seed"]):
        report["samples"].append(timed_trial(directory, fixture, job, env))
        if len(report["samples"]) % 8 == 0:
            print(f"Completed block {job['block']}/{fixture['blocks']}", file=sys.stderr, flush=True)
    if baseline.digest(manifest_path) != manifest_hash or provenance(library) != identity:
        raise RuntimeError("fixture manifest, native library or sources changed during the benchmark")
    report["utc_end"] = datetime.now(timezone.utc).isoformat()
    write_report(args.out, report)


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        print(json.dumps(worker(Path(sys.argv[2]), json.load(sys.stdin))))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True, help="local directory from parquet_revenue_fixture")
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261123, help="randomized order of adjacent pairs")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    benchmark(args)


if __name__ == "__main__":
    main()
