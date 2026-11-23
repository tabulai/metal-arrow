"""Check unchanged Polars collection against the frozen star oracle across sources and sizes."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory

import polars as pl
from polars.testing import assert_frame_equal

from bench.polars_relational import fixture, queries
from metal_arrow._context import get_context
from metal_arrow._startup import library_path
from metal_arrow.polars import MetalEngine


def check_source(source, fact, dim, oracle, context):
    query = queries.lazy_query(fact, dim, "star")
    # Explicit stock engine avoids picking up a caller's process-wide affinity.
    stock = query.collect(engine="in-memory")
    verification = oracle.verify("star", stock)
    engine = MetalEngine()
    with pl.Config():
        pl.Config.set_engine_affinity(engine)
        before = context.counters()["gpu_dispatches"]
        result = query.collect()
        dispatches = context.counters()["gpu_dispatches"] - before
    assert_frame_equal(result, stock, check_exact=True)
    if oracle.verify("star", result) != verification:
        raise AssertionError(f"{source}: ordered output differs from the reference")

    should_offload = source != "scan_parquet" and context.metal
    expected_backend = "metal" if should_offload else "polars"
    report = engine.last_execution
    if report["backend"] != expected_backend or (dispatches > 0) != should_offload:
        raise AssertionError(f"{source}: expected {expected_backend}, got {report} and {dispatches} dispatches")
    if source != "scan_parquet" and not context.metal and "requires a Metal context" not in report["reason"]:
        raise AssertionError(f"{source}: eligible query did not reach the fused operation: {report}")
    return {"source": source, "engine": report, "gpu_dispatches": dispatches, **verification}


def qualify_size(size, context):
    fact, dim = fixture.make_frames(size)
    oracle = fixture.build_oracle(size, fact, dim)
    checks = [check_source("in_memory_chunked", fact, dim, oracle, context)]
    with TemporaryDirectory(prefix="metal-arrow-parquet-") as directory:
        fact_file, dim_file = (Path(directory) / name for name in ("fact.parquet", "dim.parquet"))
        fact.write_parquet(fact_file, row_group_size=131072)
        dim.write_parquet(dim_file, row_group_size=131072)
        del fact, dim
        checks.append(check_source("scan_parquet", pl.scan_parquet(fact_file),
                                   pl.scan_parquet(dim_file), oracle, context))
        checks.append(check_source("read_parquet", pl.read_parquet(fact_file),
                                   pl.read_parquet(dim_file), oracle, context))
    return {"size": size, "oracle": oracle.summary(), "checks": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", choices=fixture.SIZES, default=["smoke", "1M", "16M"])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    context = get_context()
    report = {
        "python": platform.python_version(), "polars": pl.__version__, "macos": platform.mac_ver()[0],
        "native_library_sha256": hashlib.sha256(Path(library_path()).read_bytes()).hexdigest(),
        "metal_available": context.metal, "sizes": [qualify_size(size, context) for size in args.sizes],
    }
    output = json.dumps(report, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output)
    else:
        sys.stdout.write(output)


if __name__ == "__main__":
    main()
