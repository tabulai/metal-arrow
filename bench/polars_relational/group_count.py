"""Time the supported star query as the number of result groups grows.

One process runs stock Polars, the same lazy query through MetalEngine, and the
explicit fused call on the same in-memory frames. Only the customer table's
regions change between cases. Every engine result is checked against stock,
and the GPU dispatches of one engine collection are recorded.

Metal timings depend on what ran just before: a GPU that sat idle while the
CPU worked is slower than one kept busy. Each case therefore reports a Metal
time taken right after a stock collection and a back-to-back time.
"""
import argparse
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

import numpy as np

SIZES = (1 << 24, 1 << 20, 1 << 16)
REGIONS = (128, 257, 1_000, 10_000, 100_000, 1_000_000, 0)  # 0: one region per customer


def cases(sizes, regions):
    for rows in sizes:
        customers = rows // 8
        for count in regions:
            if count <= customers:
                label = "one per customer" if count == 0 else f"{count:,} regions"
                yield dict(name=f"{rows:,} rows, {label}", rows=rows, customers=customers, regions=count, hit=None)
    largest = max(sizes)
    # A region per customer where the facts reach only 300 customers.
    yield dict(name=f"{largest:,} rows, one per customer, 300 customers hit", rows=largest,
               customers=largest // 8, regions=0, hit=300)
    # 100 regions whose ids are spread over the int64 range.
    yield dict(name=f"{largest:,} rows, 100 spread region ids", rows=largest, customers=largest // 8,
               regions=-100, hit=None)
    # Fewer facts than customers, with a region per customer.
    yield dict(name=f"{largest // 16:,} rows, {largest // 2:,} customers, one per customer", rows=largest // 16,
               customers=largest // 2, regions=0, hit=None)


def frames(case, seed):
    import polars as pl

    rng = np.random.default_rng(seed)
    rows, customers, regions = case["rows"], case["customers"], case["regions"]
    amount = pl.Series(rng.integers(-1000, 1000, rows, dtype=np.int64)).set(pl.Series(np.arange(rows) % 31 == 0), None)
    reach = case["hit"] or customers + customers // 8  # an eighth of the keys match no customer
    fact = pl.DataFrame({"customer_id": rng.integers(0, reach, rows, dtype=np.int64), "amount": amount})
    keys = rng.permutation(customers).astype(np.int64)
    if regions == 0:
        region = keys * 3 + 1
    elif regions < 0:
        region = rng.integers(-(1 << 62), 1 << 62, -regions, dtype=np.int64)[rng.integers(0, -regions, customers)]
    else:
        region = rng.integers(0, regions, customers, dtype=np.int64)
    return fact, pl.DataFrame({"customer_id": keys, "region_id": region})


def query(fact, dim):
    import polars as pl

    return (fact.lazy().filter(pl.col("amount") > 0).join(dim.lazy(), on="customer_id", how="left")
            .group_by("region_id").agg(pl.len().alias("orders"), pl.col("amount").sum().alias("revenue"))
            .sort("region_id", nulls_last=True))


def timed(call):
    start = time.perf_counter()
    call()
    return (time.perf_counter() - start) * 1e3


def measure(case, rounds, seed):
    from metal_arrow import polars as adapter
    from metal_arrow._context import get_context

    fact, dim = frames(case, seed)
    engine, context = measure.engine, get_context()
    stock = lambda: query(fact, dim).collect()
    metal = lambda: query(fact, dim).collect(engine=engine)
    fused = lambda: adapter.fused_star_agg(fact, dim)

    expected = stock()
    before = context.counters()["gpu_dispatches"]
    result = metal()
    dispatches = context.counters()["gpu_dispatches"] - before
    if engine.last_execution["backend"] != "metal":
        raise AssertionError(f"{case['name']}: {engine.last_execution}")
    if result.schema != expected.schema or not result.equals(expected):
        raise AssertionError(f"{case['name']}: MetalEngine result differs from stock Polars")
    if fused().height != expected.height:
        raise AssertionError(f"{case['name']}: fused call returned a different number of groups")

    times = {name: [] for name in ("stock", "engine", "fused", "engine_back_to_back", "fused_back_to_back")}
    for _ in range(rounds):
        times["stock"].append(timed(stock))
        times["engine"].append(timed(metal))
        times["stock"].append(timed(stock))
        times["fused"].append(timed(fused))
    metal()
    times["engine_back_to_back"] = [timed(metal) for _ in range(rounds)]
    fused()
    times["fused_back_to_back"] = [timed(fused) for _ in range(rounds)]
    return dict(case=case["name"], fact_rows=case["rows"], customers=case["customers"], groups=expected.height,
                gpu_dispatches=dispatches, samples_ms=times,
                median_ms={name: round(statistics.median(values), 3) for name, values in times.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    parser.add_argument("--regions", type=int, nargs="+", default=REGIONS)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--seed", type=int, default=20261123)
    parser.add_argument("--library", help="native library to load; defaults to the adapter's own lookup")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.library:
        os.environ["MA_LIBRARY"] = str(Path(args.library).resolve())

    import polars as pl
    from metal_arrow.polars import MetalEngine

    measure.engine = MetalEngine()
    root = Path(__file__).resolve().parents[2]
    git = lambda *command: subprocess.run(["git", *command], cwd=root, capture_output=True, text=True).stdout.strip()
    report = dict(commit=git("rev-parse", "HEAD"), modified=bool(git("status", "--porcelain", "--untracked-files=no")),
                  library=args.library, machine=platform.machine(), macos=platform.mac_ver()[0],
                  python=sys.version.split()[0], polars=pl.__version__, polars_threads=pl.thread_pool_size(),
                  rounds=args.rounds, seed=args.seed, results=[])
    print(f"{'case':58} {'groups':>9} {'stock':>8} {'engine':>8} {'speedup':>8} {'fused':>8} {'passes':>6}")
    for case in cases(args.sizes, args.regions):
        entry = measure(case, args.rounds, args.seed)
        report["results"].append(entry)
        median = entry["median_ms"]
        print(f"{entry['case'][:58]:58} {entry['groups']:>9,} {median['stock']:8.2f} {median['engine']:8.2f} "
              f"{median['stock'] / median['engine']:7.2f}x {median['fused']:8.2f} {entry['gpu_dispatches']:>6}", flush=True)
    if args.out:
        args.out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
