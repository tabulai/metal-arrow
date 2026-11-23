"""Qualify the lazy star query on the checked-in historical OpenFlights fixture."""

from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import polars as pl
from polars.testing import assert_frame_equal

from metal_arrow._context import get_context
from metal_arrow.polars import MetalEngine


DATA = Path(__file__).resolve().parents[1] / "data" / "aviation"


def route_oracle(countries):
    """Compute carrier coverage directly from the original CSVs using Python sets."""
    with (DATA / "airports.csv").open(encoding="utf-8", newline="") as stream:
        country_by_airport = {int(row["airport_id"]): row["country"] for row in csv.DictReader(stream)}
    carriers = defaultdict(set)
    with (DATA / "routes.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            carriers[(int(row["source_airport_id"]), int(row["destination_airport_id"]))].add(row["airline"])
    totals = defaultdict(lambda: [0, 0])
    for (origin, _destination), airlines in carriers.items():
        if len(airlines) > 1:
            group = totals[countries.index(country_by_airport[origin])]
            group[0] += 1
            group[1] += len(airlines)
    return [(group, pairs, pairs, listings) for group, (pairs, listings) in sorted(totals.items())]


def main():
    manifest = json.loads((DATA / "manifest.json").read_text())
    sources = {}
    for name in ("airports.csv", "routes.csv"):
        sources[name] = hashlib.sha256((DATA / name).read_bytes()).hexdigest()
        if sources[name] != manifest["files"][name]["sha256"]:
            raise AssertionError(f"{name} differs from the frozen aviation fixture")

    countries = manifest["countries"]
    country_ids = {country: index for index, country in enumerate(countries)}
    airports = pl.read_csv(DATA / "airports.csv", columns=["airport_id", "country"])
    routes = pl.read_csv(DATA / "routes.csv", columns=["source_airport_id", "destination_airport_id", "airline"])
    dimensions = airports.select(
        pl.col("airport_id").alias("source_airport_id"),
        pl.col("country").replace_strict(country_ids, return_dtype=pl.Int64).alias("country_id"),
    )
    # One fact per directional origin/destination pair. Code-share listings
    # are included; distinct airline codes represent advertised coverage.
    facts = routes.group_by("source_airport_id", "destination_airport_id").agg(
        pl.col("airline").n_unique().cast(pl.Int64).alias("carriers")
    )
    query = (
        facts.lazy()
        .filter(pl.col("carriers") > 1)
        .join(dimensions.lazy(), on="source_airport_id", how="left")
        .group_by("country_id")
        .agg(pl.len().alias("routes"), pl.col("carriers").count().alias("valid"),
             pl.col("carriers").sum().alias("carrier_listings"))
        .sort("country_id", nulls_last=True)
    )
    stock = query.collect()
    engine = MetalEngine()
    context = get_context()
    before = context.counters()["gpu_dispatches"]
    with pl.Config():
        pl.Config.set_engine_affinity(engine)
        actual = query.collect()
    dispatches = context.counters()["gpu_dispatches"] - before
    assert_frame_equal(actual, stock, check_exact=True)
    expected_types = [pl.Int64, pl.get_index_type(), pl.get_index_type(), pl.Int64]
    if actual.dtypes != expected_types or actual.rows() != route_oracle(countries):
        raise AssertionError("result differs from the CSV oracle or expected schema")
    route = engine.last_execution
    if context.metal:
        if route["backend"] != "metal" or dispatches < 1:
            raise AssertionError(f"expected physical Metal dispatch for the route query: {route}")
    elif route["backend"] != "polars" or "requires a Metal context" not in route["reason"] or dispatches != 0:
        raise AssertionError(f"expected the matched query to decline on a CPU-only context: {route}")

    report = {
        "fixture": manifest["fixture_id"],
        "source": "OpenFlights historic routes and airports, see bench/data/aviation/LICENSE.md",
        "sha256": sources,
        "polars": pl.__version__,
        "airport_rows": airports.height,
        "route_records": routes.height,
        "directional_pairs": facts.height,
        "multi_carrier_pairs": actual["routes"].sum(),
        "multi_carrier_listings": actual["carrier_listings"].sum(),
        "columns": actual.columns,
        "dtypes": [str(dtype) for dtype in actual.dtypes],
        "rows": actual.rows(),
        "countries_by_id": countries,
        "matched_stock_and_csv_oracle": True,
        "engine_report": route,
        "metal_context": context.metal,
        "gpu_dispatches": dispatches,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
