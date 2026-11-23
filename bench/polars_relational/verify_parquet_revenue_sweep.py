"""Verify file-backed revenue trials and locate crossover brackets among the measured sizes."""
import argparse
import gzip
import json
from pathlib import Path

from bench.polars_relational import parquet_revenue_verify as parquet
from bench.polars_relational.revenue_sweep import QUERIES, REGIMES
from bench.polars_relational.verify_revenue_sweep import _digest, _require


def crossovers(timings):
    results = []
    for query in QUERIES:
        for regime in REGIMES:
            cells = sorted((c for c in timings if c["query"] == query and c["regime"] == regime),
                           key=lambda c: c["fact_rows"])
            first_win = next((c for c in cells if c["median_paired_stock_over_engine"] > 1), None)
            # A tie still belongs below the crossover. An empty upper bound
            # means that Metal did not stay ahead through the largest tested size.
            last_nonwin = max((i for i, c in enumerate(cells) if c["median_paired_stock_over_engine"] <= 1),
                              default=-1)
            lower = cells[last_nonwin] if last_nonwin >= 0 else None
            upper = cells[last_nonwin + 1] if last_nonwin + 1 < len(cells) else None
            results.append({"query": query, "regime": regime,
                            "first_median_win_rows": first_win["fact_rows"] if first_win else None,
                            "last_median_nonwin_rows": lower["fact_rows"] if lower else None,
                            "last_nonwin_engine_beats_stock_blocks": lower["engine_beats_stock_blocks"] if lower else None,
                            "sustained_median_win_rows": upper["fact_rows"] if upper else None,
                            "sustained_start_engine_beats_stock_blocks": upper["engine_beats_stock_blocks"] if upper else None})
    return results


def verify(report):
    parquet.check_run(report, "polars-parquet-revenue-size-sweep")
    _require(_digest(report["source_sha256"].get("bench/polars_relational/parquet_revenue_sweep.py")),
             "missing Parquet sweep runner hash")
    _require(sorted(report["queries"]) == sorted(QUERIES), "incorrect sweep queries")
    sizes, blocks, input_seed = report["sizes"], report["blocks"], report["input_seed"]
    _require(sizes and all(type(n) is int and n >= 64 for n in sizes) and len(set(sizes)) == len(sizes),
             "invalid sweep sizes")
    _require(type(blocks) is int and blocks > 0 and type(input_seed) is int and input_seed >= 0
             and type(report["schedule_seed"]) is int, "invalid sweep blocks or seeds")
    expected = {str(rows) for rows in sizes}
    _require(set(report["fixtures"]) == set(report["fixture_manifest_sha256"]) == expected,
             "missing or unexpected size-specific fixture")
    fixtures = {}
    for rows in sizes:
        fixture = report["fixtures"][str(rows)]
        parquet.check_manifest(fixture, report["fixture_manifest_sha256"][str(rows)])
        _require((fixture["fact_rows"], fixture["blocks"], fixture["input_seed"]) == (rows, blocks, input_seed)
                 and fixture["row_group_rows"] == min(262144, rows // 8) and fixture["compression"] == "zstd",
                 "fixture configuration differs from the sweep")
        fixtures[rows] = fixture
    timings = parquet.paired_timings(report, fixtures, sizes, blocks, input_seed)
    return {"blocks": blocks, "sizes": sorted(sizes), "physical_engine_dispatch_verified": True,
            "timings": timings, "crossovers": crossovers(timings)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="raw Parquet sweep (.json or .json.gz)")
    args = parser.parse_args()
    opener = gzip.open if args.report.suffix == ".gz" else open
    try:
        with opener(args.report, "rt") as stream:
            summary = verify(json.load(stream))
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"Report did not verify: {error}\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
