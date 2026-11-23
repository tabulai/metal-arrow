"""Measure both Parquet revenue queries in adjacent stock/Metal pairs across file sizes."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys

from bench.polars_relational import baseline, parquet_revenue, parquet_revenue_fixture, revenue_sweep

SIZES = (4096, 32768, 131072, 262144, 524288, 1048576, 2097152, 4194304,
         8388608, 16777216, 33554432, 50331648, 67108864)


def row_group_rows(rows):
    # Preserve multiple prunable row groups on small inputs. The large files
    # use the 262,144-row groups from the single-size Parquet comparison.
    return min(262144, rows // 8)


def provenance(library):
    identity = parquet_revenue.provenance(library)
    identity["source_sha256"].update(baseline.source_hashes([Path(__file__)]))
    return identity


def benchmark(args):
    directory = args.directory.resolve(strict=True)
    library = args.library.resolve(strict=True)
    fixtures, manifest_hashes = {}, {}
    for rows in args.sizes:
        path = directory / str(rows) / "manifest.json"
        content = path.read_bytes()
        fixture = json.loads(content)
        expected = {"fact_rows": rows, "row_group_rows": row_group_rows(rows),
                    "input_seed": args.input_seed, "blocks": args.blocks}
        if any(fixture.get(k) != v for k, v in expected.items()):
            raise ValueError(f"{path} does not match this sweep; prepare a matching fixture directory")
        fixtures[str(rows)] = fixture
        manifest_hashes[str(rows)] = hashlib.sha256(content).hexdigest()

    env, info = parquet_revenue.benchmark_environment(library, args.threads)
    identity = provenance(library)
    report = {"workload": "polars-parquet-revenue-size-sweep", "revision": 1, "sizes": args.sizes,
              "queries": list(revenue_sweep.QUERIES), "blocks": args.blocks, "input_seed": args.input_seed,
              "fixtures": fixtures, "fixture_manifest_sha256": manifest_hashes, "schedule_seed": args.seed,
              "cache_policy": parquet_revenue.CACHE_POLICY, "versions": {"1.44.2": info},
              "host": platform.machine(), "macos": platform.mac_ver()[0], "gpu_inventory": baseline.gpu_inventory(),
              **identity, "utc_start": datetime.now(timezone.utc).isoformat(), "samples": []}
    per_block = len(args.sizes) * len(revenue_sweep.QUERIES) * len(revenue_sweep.REGIMES) * 2
    for job in revenue_sweep.schedule(args.sizes, args.blocks, args.seed, args.input_seed):
        size = str(job["fact_rows"])
        sample = parquet_revenue.timed_trial(directory / size, fixtures[size], job, env)
        report["samples"].append(sample)
        if len(report["samples"]) % per_block == 0:
            print(f"Completed block {job['block']}/{args.blocks} ({len(report['samples'])} timed trials)",
                  file=sys.stderr, flush=True)

    if provenance(library) != identity:
        raise RuntimeError("native library, benchmark sources or engine changed during timing")
    for size, digest in manifest_hashes.items():
        if baseline.digest(directory / size / "manifest.json") != digest:
            raise RuntimeError(f"fixture manifest changed during timing for {size} rows")
    report["utc_end"] = datetime.now(timezone.utc).isoformat()
    parquet_revenue.write_report(args.out, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="generate and verify input files without timing queries")
    parser.add_argument("--directory", required=True, type=Path, help="fixture root with one subdirectory per row count")
    parser.add_argument("--sizes", nargs="+", type=int, default=list(SIZES), help="fact rows; dimension rows are one eighth")
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--input-seed", type=int, default=parquet_revenue_fixture.DEFAULT_INPUT_SEED)
    parser.add_argument("--seed", type=int, default=20261123, help="randomized order of sizes, queries, regimes and arms")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--library", type=Path, help="Metal library for timed trials")
    parser.add_argument("--out", type=Path, help="destination JSON or JSON.gz for the timed sweep")
    args = parser.parse_args()
    if min(args.sizes) < 64 or min(args.threads, args.blocks) < 1 or args.input_seed < 0:
        parser.error("use at least 64 rows, positive threads and blocks, and a nonnegative input seed")
    if len(set(args.sizes)) != len(args.sizes):
        parser.error("row counts must be distinct")
    if args.prepare:
        for rows in args.sizes:
            parquet_revenue_fixture.generate(args.directory / str(rows), rows, row_group_rows(rows),
                                            args.blocks, args.input_seed)
    else:
        if args.library is None or args.out is None:
            parser.error("timing requires --library and --out; run --prepare to generate the inputs first")
        benchmark(args)


if __name__ == "__main__":
    main()
