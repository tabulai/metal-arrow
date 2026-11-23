"""Compare stock and MetalEngine revenue queries across sizes and fresh input frames."""
import argparse
from datetime import datetime, timezone
import gzip
import itertools
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
from time import perf_counter_ns

from bench.polars_relational import baseline

QUERIES = ("revenue", "orders_revenue")
REGIMES = ("first", "repeated_fresh")
SIZES = (4096, 32768, 65536, 131072, 262144, 524288, 1048576, 2097152,
         4194304, 8388608, 12582912, 16777216, 20971520, 25165824, 33554432)
MODULE = "bench.polars_relational.revenue_sweep"


def worker(job):
    import polars as pl
    from bench.polars_relational import fixture, queries

    if "metal_arrow" in sys.modules:
        raise RuntimeError("adapter loaded before the first collection")

    rows, seed = job["fact_rows"], job["seed"]
    on_metal = job["mode"] == "engine"
    engine = None

    def collect(frames):
        nonlocal engine
        if on_metal and engine is None:
            from metal_arrow.polars import MetalEngine
            engine = MetalEngine()
        plan = queries.lazy_query(*frames, job["query"])
        return plan.collect(engine=engine) if on_metal else plan.collect()

    sample = {**job, "pid": os.getpid()}
    before = {}
    if job["regime"] == "repeated_fresh":
        warm_frames = fixture.make_sweep_frames(rows, job["warm_seed"])
        warm_result = collect(warm_frames)
        # Save the small materialized answer for verification after timing, then
        # release the result. Keep both warm source frames live for the whole trial.
        warm_rows, warm_schema = warm_result.rows(), warm_result.schema
        del warm_result
        if on_metal:
            from metal_arrow._context import get_context
            before = get_context().counters()
            sample["warm_engine_execution"] = dict(engine.last_execution)
            sample["warm_gpu_dispatches"] = before["gpu_dispatches"]
            if sample["warm_engine_execution"]["backend"] != "metal" or not sample["warm_gpu_dispatches"]:
                raise AssertionError("warm-up did not execute on Metal")

    frames = fixture.make_sweep_frames(rows, seed)
    begin = perf_counter_ns()
    result = collect(frames)
    sample["elapsed_ms"] = (perf_counter_ns() - begin) / 1e6

    if on_metal:
        from metal_arrow._context import get_context
        context = get_context()
        if Path(context.lib._name).resolve() != Path(os.environ["MA_LIBRARY"]):
            raise RuntimeError("query loaded a different native library")
        sample["native_counters"] = {k: n - before.get(k, 0) for k, n in context.counters().items()}
        sample["engine_execution"] = dict(engine.last_execution)
        if sample["engine_execution"]["backend"] != "metal" or sample["native_counters"]["gpu_dispatches"] < 1:
            raise AssertionError(f"timed collection did not execute on Metal: {job}")
        bridge = context._native
        sample["native_extension_sha256"] = baseline.digest(Path(bridge.raw.__file__)) if bridge else None
    elif "metal_arrow" in sys.modules:
        raise RuntimeError("stock trial imported the adapter")

    oracle = fixture.build_sweep_oracle(rows, *frames)
    sample["verification"] = oracle.verify(job["query"], result)
    sample["oracle"] = oracle.summary()
    if job["regime"] == "repeated_fresh":
        fixture.assert_disjoint_inputs(warm_frames, frames)
        sample["warm_inputs_disjoint"] = True
        warm_oracle = fixture.build_sweep_oracle(rows, *warm_frames)
        saved_result = pl.DataFrame(warm_rows, schema=warm_schema, orient="row")
        sample["warm_verification"] = warm_oracle.verify(job["query"], saved_result)
        sample["warm_oracle"] = warm_oracle.summary()
    return sample


def schedule(sizes, blocks, schedule_seed, input_seed):
    rng = random.Random(schedule_seed)
    for block in range(1, blocks + 1):
        seed = input_seed + 2 * (block - 1)
        cells = list(itertools.product(sizes, QUERIES, REGIMES))
        rng.shuffle(cells)
        for rows, query, regime in cells:
            pair = {"block": block, "fact_rows": rows, "query": query, "regime": regime, "seed": seed}
            if regime == "repeated_fresh":
                pair["warm_seed"] = seed + 1
            modes = ["lazy", "engine"]
            rng.shuffle(modes)
            for mode in modes:
                yield {**pair, "mode": mode}


def provenance(library):
    # Include the shared runner, fixture, queries and both frozen input manifests.
    manifest = json.loads(baseline.MANIFEST.read_text())
    identity = baseline.provenance(library, manifest)
    identity["source_sha256"].update(baseline.source_hashes([Path(__file__)]))
    return identity


def benchmark(args):
    library = args.library.resolve(strict=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("MA_", "POLARS_"))}
    env.update(POLARS_MAX_THREADS=str(args.threads), MA_LIBRARY=str(library),
               PYTHONPATH=str(baseline.ROOT / "python"))
    info = baseline.child("--environment", env)
    if info["polars"] != "1.44.2" or info["threads"] != args.threads:
        raise RuntimeError(f"benchmark requires Polars 1.44.2 and {args.threads} threads, got {info}")

    identity = provenance(library)
    report = {"workload": "polars-revenue-size-sweep", "revision": 1, "sizes": args.sizes,
              "queries": list(QUERIES), "blocks": args.blocks, "input_seed": args.input_seed,
              "schedule_seed": args.seed, "gpu_inventory": baseline.gpu_inventory(),
              "versions": {"1.44.2": info}, "host": platform.machine(), "macos": platform.mac_ver()[0],
              "platform": platform.platform(), **identity, "utc_start": datetime.now(timezone.utc).isoformat(),
              "samples": []}

    jobs_per_block = 2 * len(REGIMES) * len(QUERIES) * len(args.sizes)
    for job in schedule(args.sizes, args.blocks, args.seed, args.input_seed):
        proc = subprocess.run([sys.executable, "-B", "-m", MODULE, "--worker"], cwd=baseline.ROOT, env=env,
                              input=json.dumps(job), capture_output=True, text=True)
        if proc.returncode:
            raise RuntimeError(f"worker failed for {job}\n{proc.stderr}")
        report["samples"].append(json.loads(proc.stdout))
        if len(report["samples"]) % jobs_per_block == 0:
            print(f"Completed block {job['block']}/{args.blocks} ({len(report['samples'])} trials)",
                  file=sys.stderr, flush=True)
    if identity != provenance(library):
        raise RuntimeError("benchmark sources, engine, library or archive changed during timing")
    report["utc_end"] = datetime.now(timezone.utc).isoformat()
    data = (json.dumps(report, indent=2) + "\n").encode()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(gzip.compress(data, mtime=0) if args.out.suffix == ".gz" else data)


def main():
    if sys.argv[1:] == ["--worker"]:
        print(json.dumps(worker(json.load(sys.stdin))))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=list(SIZES), help="number of fact rows at each size")
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261123, help="randomized trial schedule seed")
    parser.add_argument("--input-seed", type=int, default=20261106, help="first block's timed data seed")
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if min(args.blocks, args.threads, *args.sizes) < 1 or args.input_seed < 0:
        parser.error("sizes, blocks and threads must be positive and the input seed nonnegative")
    if len(args.sizes) != len(set(args.sizes)):
        parser.error("duplicate row counts")
    benchmark(args)


if __name__ == "__main__":
    main()
