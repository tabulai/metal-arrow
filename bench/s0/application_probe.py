"""Frozen real aviation application baselines; no Metal Arrow implementation.

All input is checked in. Running this module never downloads or generates data.
run(repeat=3) returns P1_REAL, G1_REAL and GEO1_REAL workload records.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
from pathlib import Path
import time

from bench.s0 import geo_probe, graph_probe


DATA = Path(__file__).resolve().parents[1] / "data" / "aviation"
MANIFEST = DATA / "manifest.json"
AIRPORT_COLUMNS = ["source_row", "airport_id", "name", "city", "country", "iata",
                   "icao", "longitude", "latitude", "altitude_ft"]


def _require(condition, message):
    if not condition:
        raise AssertionError(message)


def _digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, allow_nan=False,
                                    sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _manifest():
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def _fixture():
    """Verify bounded checked-in files before decoding them."""
    manifest = _manifest()
    budget = manifest["memory_budget"]
    total = 0
    for name, spec in manifest["files"].items():
        path = DATA / name
        size = path.stat().st_size
        total += size
        _require(size <= budget["max_single_fixture_bytes"], f"{name}: file budget exceeded")
        _require(size == spec["bytes"], f"{name}: frozen size changed")
        _require(hashlib.sha256(path.read_bytes()).hexdigest() == spec["sha256"],
                 f"{name}: frozen SHA256 changed")
    _require(total <= budget["max_total_fixture_bytes"], "Total fixture budget exceeded")
    with (DATA / "airports.csv").open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        _require(reader.fieldnames == AIRPORT_COLUMNS, "Airport schema changed")
        airports = list(reader)
    for row in airports:
        for key in ("source_row", "airport_id", "altitude_ft"):
            row[key] = int(row[key])
        for key in ("longitude", "latitude"):
            row[key] = float(row[key])
        for key in ("iata", "icao"):
            row[key] = row[key] or None
    with (DATA / "routes.csv").open(encoding="utf-8", newline="") as handle:
        routes = list(csv.DictReader(handle))
    for row in routes:
        for key in ("source_row", "source_airport_id", "destination_airport_id", "stops"):
            row[key] = int(row[key])
    zones = json.loads((DATA / "countries.geojson").read_text(encoding="utf-8"))["features"]
    _require(len(airports) == 871 and len(routes) == 6554 and len(zones) == 9,
             "Frozen application dimensions changed")
    _require(len(airports) <= budget["max_airport_rows"]
             and len(routes) <= budget["max_route_rows"]
             and len(zones) <= budget["max_zones"], "Decoded row budget exceeded")
    coordinate_pairs = sum(len(ring) for zone in zones
                           for polygon in zone["geometry"]["coordinates"] for ring in polygon)
    _require(coordinate_pairs == 4000 and coordinate_pairs <= budget["max_coordinate_pairs"],
             "Coordinate budget or frozen geometry changed")
    ids = {row["airport_id"] for row in airports}
    _require(len(ids) == len(airports), "Duplicate airport ID")
    _require(all(row[key] in ids for row in routes
                 for key in ("source_airport_id", "destination_airport_id")),
             "Dangling route endpoint")
    return manifest, airports, routes, zones


def _pandas_oracle(airports):
    selected = [row for row in airports if "Airport" in row["name"] and row["altitude_ft"] >= 0]
    dictionary, counts, codes = [], [], []
    for row in selected:
        country = row["country"]
        if country not in dictionary:
            dictionary.append(country)
            counts.append(0)
        code = dictionary.index(country)
        codes.append(code)
        counts[code] += 1
    pairs = sorted(zip(selected, codes), key=lambda item: item[0]["country"])
    return {"dictionary": dictionary, "counts": counts,
            "rows": [[*(row[key] for key in AIRPORT_COLUMNS), code] for row, code in pairs]}


def _graph_oracle(routes, seeds=(507, 1382), hops=2):
    vertices = sorted({row[key] for row in routes
                       for key in ("source_airport_id", "destination_airport_id")})
    reached = set(seeds)
    _require(reached <= set(vertices), "Graph seed absent")
    for _ in range(hops):
        reached |= {row["source_airport_id"] for row in routes
                    if row["destination_airport_id"] in reached}
    return {"airport_ids": sorted(reached),
            "source_route_rows": [row["source_row"] for row in routes
                                  if row["source_airport_id"] in reached
                                  and row["destination_airport_id"] in reached]}


def _geo_inputs(airports, zones, np, shapely):
    selected = [row for row in airports if row["iata"] is not None]
    xy = np.asarray([[row["longitude"], row["latitude"]] for row in selected], dtype=np.float64)
    geometries = [shapely.geometry.shape(zone["geometry"]) for zone in zones]
    _require(all(shapely.is_valid(geometry) for geometry in geometries),
             "Invalid country geometry")
    counts = np.asarray([sum(row["country"] == zone["properties"]["country"]
                             for row in airports) for zone in zones], dtype=np.float32)
    return selected, xy, geometries, counts


def _geo_oracle(airports, zones, np, shapely):
    selected, xy, geometries, counts = _geo_inputs(airports, zones, np, shapely)
    points = shapely.points(xy)
    labels = np.full(len(selected), -1, dtype=np.int32)
    for index, geometry in enumerate(geometries):
        matches = np.asarray(shapely.intersects(points, geometry))
        _require(not np.any(matches & (labels >= 0)), "Fixture has ambiguous polygon matches")
        labels[matches] = index
    values = np.where(labels >= 0, counts[np.maximum(labels, 0)], 0).astype(np.float32)
    altitude = np.asarray([row["altitude_ft"] for row in selected], dtype=np.float32)
    features = np.column_stack((altitude, values, altitude * values)).astype(np.float32)
    return {"airport_ids": [row["airport_id"] for row in selected],
            "zone_labels": labels.tolist(), "features": features.tolist()}


def _frozen_oracle(manifest, name, output):
    checksum = _digest(output)
    _require(checksum == manifest["workloads"][name]["output_sha256"],
             f"{name}: independent oracle differs from frozen output")
    return checksum


def contracts():
    """Validate real fixtures and independently recompute frozen reference outputs."""
    records = []
    try:
        manifest, airports, routes, zones = _fixture()
        records.append({"name": "application.fixture_integrity", "status": "pass", "details": {
            "airports": len(airports), "routes": len(routes), "countries": len(zones),
            "checked_in_files": manifest["files"], "memory_budget": manifest["memory_budget"]}})
        for name, output in (("P1_REAL", _pandas_oracle(airports)),
                             ("G1_REAL", _graph_oracle(routes))):
            checksum = _frozen_oracle(manifest, name, output)
            records.append({"name": f"application.{name}.oracle", "status": "pass",
                            "details": {"output_sha256": checksum}})
    except Exception as exc:
        records.append({"name": "application.fixture_oracle", "status": "fail",
                        "details": {"error": f"{type(exc).__name__}: {exc}"}})
        return records
    try:
        np, shapely = geo_probe._imports("numpy", "shapely")
        checksum = _frozen_oracle(manifest, "GEO1_REAL", _geo_oracle(airports, zones, np, shapely))
        records.append({"name": "application.GEO1_REAL.oracle", "status": "pass",
                        "details": {"output_sha256": checksum, "oracle": "Shapely/GEOS float64"}})
    except geo_probe.DependencyUnavailable as exc:
        records.append({"name": "application.GEO1_REAL.oracle", "status": "unavailable",
                        "details": {"reason": str(exc)}})
    except Exception as exc:
        records.append({"name": "application.GEO1_REAL.oracle", "status": "fail",
                        "details": {"error": f"{type(exc).__name__}: {exc}"}})
    return records


def _timed(report, name, function):
    start = time.perf_counter_ns()
    output = function()
    report["phases_ms"].setdefault(name, []).append((time.perf_counter_ns() - start) / 1e6)
    return output


def pandas_fixtures(airports, pd, pa):
    fixtures = {}
    strings = ["name", "city", "country", "iata", "icao"]
    for variant in ("default", "arrow", "mixed"):
        frame = pd.DataFrame(airports, columns=AIRPORT_COLUMNS).set_index("source_row")
        if variant == "arrow":
            for key in frame:
                dtype = (pa.large_string() if key in strings else
                         pa.float64() if key in ("longitude", "latitude") else pa.int64())
                frame[key] = frame[key].astype(pd.ArrowDtype(dtype))
        elif variant == "mixed":
            for key in strings:
                frame[key] = frame[key].astype("string[pyarrow]")
            frame["altitude_ft"] = frame["altitude_ft"].astype("Int64")
        fixtures[variant] = frame, pa.Table.from_pandas(frame, preserve_index=True)
    return fixtures


def measure_pandas_pipeline(table, variant, report, pd):
    """Run the P1_REAL timed phases on a previously prepared Arrow table."""
    start = time.perf_counter_ns()
    frame = _timed(report, f"{variant}.ingest", table.to_pandas)
    selected = _timed(report, f"{variant}.filter", lambda: frame.loc[
        frame["name"].str.contains("Airport", regex=False, na=False)
        & (frame["altitude_ft"] >= 0)])

    def factorize():
        codes, unique = pd.factorize(selected["country"], sort=False)
        counts = (pd.Series(codes).value_counts(sort=False)
                  .reindex(range(len(unique)), fill_value=0).tolist())
        return codes, unique.tolist(), counts

    codes, dictionary, counts = _timed(report, f"{variant}.factorize_count", factorize)
    output = _timed(report, f"{variant}.stable_sort", lambda: selected.assign(
        factor_code=codes).sort_values("country", kind="stable"))
    elapsed = (time.perf_counter_ns() - start) / 1e6
    return elapsed, output, dictionary, counts


def _pandas(report, manifest, airports, routes, zones, repeat):
    pd, pa = geo_probe._imports("pandas", "pyarrow")
    oracle = _pandas_oracle(airports)
    _frozen_oracle(manifest, "P1_REAL", oracle)
    fixtures = pandas_fixtures(airports, pd, pa)
    report["details"]["modules"] = geo_probe._provenance(pd, pa)
    report["details"]["variant_dtypes"] = {}
    for _ in range(repeat):
        total, verification = 0.0, 0.0
        for variant, (source, table) in fixtures.items():
            elapsed, output, dictionary, counts = measure_pandas_pipeline(table, variant, report, pd)
            total += elapsed
            verify_start = time.perf_counter_ns()
            _require(output[source.columns].dtypes.equals(source.dtypes), "P1_REAL dtype changed")
            _require(output.index.name == source.index.name, "P1_REAL index name changed")
            rows = [[None if pd.isna(value) else
                     value.item() if hasattr(value, "item") else value for value in row]
                    for row in output.itertuples(index=True, name=None)]
            actual = {"dictionary": dictionary, "counts": counts, "rows": rows}
            _require(actual == oracle, f"P1_REAL {variant}: logical output changed")
            _require(_digest(actual) == manifest["workloads"]["P1_REAL"]["output_sha256"],
                     "P1_REAL digest changed")
            verification += (time.perf_counter_ns() - verify_start) / 1e6
            report["details"]["variant_dtypes"][variant] = {
                name: repr(dtype) for name, dtype in output.dtypes.items()}
        report["iterations_ms"].append(total)
        report["details"]["verification_ms"].append(verification)
    report["checks"] = {"three_dtype_variants": True, "index_and_dtypes": True,
                        "independent_oracle": True, "fully_materialized": True}
    report["details"]["selected_rows"] = len(oracle["rows"])


def _graph(report, manifest, airports, routes, zones, repeat):
    np, pa, mg = graph_probe._dependencies()
    oracle = _graph_oracle(routes)
    _frozen_oracle(manifest, "G1_REAL", oracle)
    table = pa.table({key: [row[key] for row in routes]
                      for key in ("source_airport_id", "destination_airport_id", "source_row")})
    report["details"].update(graph_probe._provenance(mg))
    report["details"]["telemetry"] = []
    for _ in range(repeat):
        start = time.perf_counter_ns()
        src, dst = _timed(report, "arrow_to_numpy", lambda: tuple(
            table[key].to_numpy(zero_copy_only=False)
            for key in ("source_airport_id", "destination_airport_id")))
        graph = _timed(report, "build_and_factorize", lambda: mg.Graph.from_edges(src, dst, directed=True))
        vs, es = _timed(report, "query_with_lazy_transpose", lambda: mg.k_hop(
            graph, graph.index_of([507, 1382]), k=2, direction="in"))
        outputs = _timed(report, "arrow_output", lambda: (
            pa.array(graph.external_ids[vs], type=pa.int64()),
            table["source_row"].take(pa.array(es))))
        report["iterations_ms"].append((time.perf_counter_ns() - start) / 1e6)
        verify_start = time.perf_counter_ns()
        actual = {"airport_ids": outputs[0].to_pylist(), "source_route_rows": outputs[1].to_pylist()}
        _require(actual == oracle, "G1_REAL reachability or original route identity changed")
        _require(_digest(actual) == manifest["workloads"]["G1_REAL"]["output_sha256"],
                 "G1_REAL digest changed")
        report["details"]["verification_ms"].append((time.perf_counter_ns() - verify_start) / 1e6)
        report["details"]["telemetry"].append(dict(mg.last_run_info()))
    report["checks"] = {"independent_reachability": True, "original_edge_identity": True,
                        "fully_materialized": True}
    report["details"].update(vertices=len(set(src) | set(dst)),
                             reached_vertices=len(oracle["airport_ids"]),
                             selected_edges=len(oracle["source_route_rows"]))


def _geospatial(report, manifest, airports, routes, zones, repeat):
    np, pa, pc, gpd, shapely, mx = geo_probe._imports(
        "numpy", "pyarrow", "pyarrow.compute", "geopandas", "shapely", "mlx.core")
    geo_probe._require_gpu(mx)
    ms = geo_probe._domain()
    oracle = _geo_oracle(airports, zones, np, shapely)
    _frozen_oracle(manifest, "GEO1_REAL", oracle)
    _, _, geometries, country_counts = _geo_inputs(airports, zones, np, shapely)
    points = gpd.GeoDataFrame(airports, geometry=shapely.points(
        [[row["longitude"], row["latitude"]] for row in airports]), crs="EPSG:4326")
    countries = gpd.GeoDataFrame({"airport_count": country_counts}, geometry=geometries, crs="EPSG:4326")
    point_table = pa.table(points.to_arrow(geometry_encoding="geoarrow", include_z=False))
    zone_table = pa.table(countries.to_arrow(geometry_encoding="geoarrow", include_z=False))
    from_coords = importlib.import_module("mlx_geospatial._ingest").as_point_array
    report["details"].update(modules=geo_probe._provenance(np, pa, gpd, shapely, mx),
                              domain=geo_probe._domain_provenance(ms),
                              known_label_snapshot_copied_bytes=[])
    for _ in range(repeat):
        start = time.perf_counter_ns()
        selected = _timed(report, "attribute_filter", lambda: point_table.filter(
            pc.is_valid(point_table["iata"])))
        point_frame, zone_frame = _timed(report, "geoarrow_to_geopandas", lambda: (
            gpd.GeoDataFrame.from_arrow(selected), gpd.GeoDataFrame.from_arrow(zone_table)))
        xy = _timed(report, "point_coordinates", lambda: from_coords(point_frame))

        def ingest_polygons():
            polygons = ms.PolygonSet(zone_frame)
            mx.eval(polygons.coords, polygons.ring_offsets,
                    polygons.geom_ring_offsets, polygons.bboxes_local)
            return polygons

        polygons = _timed(report, "polygon_ingest", ingest_polygons)
        index = _timed(report, "index_build", lambda: ms.GridIndex(polygons))

        def query():
            labels = index.query(xy, backend="gpu", predicate="intersects", exact_boundary=True)
            mx.eval(labels)
            return labels

        labels = _timed(report, "query_local_conversion_exact_refinement", query)

        def features():
            # Host queries return NumPy. Snapshot before MLX ingress because
            # implicit ndarray arguments can donate even read-only Arrow views.
            # Retaining alone is not a general immutability guarantee.
            snapshot = np.array(labels, dtype=np.int32, copy=True)
            device_labels = mx.array(snapshot, dtype=mx.int32)
            values = mx.array(country_counts)
            gathered = mx.where(device_labels >= 0,
                                mx.take(values, mx.maximum(device_labels, 0)), 0)
            altitude = mx.array(point_frame["altitude_ft"].to_numpy(), dtype=mx.float32)
            result = mx.stack((altitude, gathered, altitude * gathered), axis=1)
            mx.eval(result)
            return result

        feature_values = _timed(report, "gather_mlx_features", features)
        report["details"]["known_label_snapshot_copied_bytes"].append(len(labels) * 4)
        actual_ids, actual_labels, actual_features = _timed(report, "output_materialize", lambda: (
            point_frame["airport_id"].to_numpy(dtype=np.int64, copy=True),
            np.array(labels, dtype=np.int32), np.array(feature_values, dtype=np.float32)))
        report["iterations_ms"].append((time.perf_counter_ns() - start) / 1e6)
        verify_start = time.perf_counter_ns()
        actual = {"airport_ids": actual_ids.tolist(), "zone_labels": actual_labels.tolist(),
                  "features": actual_features.tolist()}
        _require(actual == oracle, "GEO1_REAL labels/features differ from float64 GEOS oracle")
        _require(_digest(actual) == manifest["workloads"]["GEO1_REAL"]["output_sha256"],
                 "GEO1_REAL digest changed")
        report["details"]["verification_ms"].append((time.perf_counter_ns() - verify_start) / 1e6)
    report["checks"] = {"geos_oracle": True, "original_airport_identity": True,
                        "float32_features": True, "fully_materialized": True}
    report["details"].update(selected_rows=len(oracle["airport_ids"]),
                              unmatched_rows=oracle["zone_labels"].count(-1),
                              exact_boundary=True, zone_count=len(zones))


def run(repeat=3):
    """Return three small, fixed application baselines; no scaling or downloads."""
    if isinstance(repeat, bool) or not isinstance(repeat, int) or repeat < 1:
        raise ValueError("repeat must be a positive integer")
    manifest = _manifest()
    records = []
    for name, function in (("P1_REAL", _pandas), ("G1_REAL", _graph), ("GEO1_REAL", _geospatial)):
        record = {"id": name, "status": "unavailable",
                  "rows": manifest["workloads"][name]["rows"], "seed": None,
                  "iterations_ms": [], "phases_ms": {}, "output_sha256": None, "checks": {},
                  "details": {"repeat": repeat, "fixture": "aviation-v1", "fixture_kind": "observed",
                              "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
                              "memory_budget": manifest["memory_budget"],
                              "timing": manifest["workloads"][name]["timing"],
                              "verification_ms": [], "speedup_claim": False,
                              "native_adapter_implemented": False}}
        try:
            loaded, airports, routes, zones = _fixture()
            function(record, loaded, airports, routes, zones, repeat)
            record["status"] = "pass"
            record["output_sha256"] = manifest["workloads"][name]["output_sha256"]
        except (geo_probe.DependencyUnavailable, graph_probe.Unavailable) as exc:
            record["details"]["reason"] = str(exc)
        except Exception as exc:
            record["status"] = "fail"
            record["details"]["error"] = f"{type(exc).__name__}: {exc}"
        records.append(record)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    output = {"contracts": contracts(), "workloads": run(args.repeat)}
    print(json.dumps(output, indent=2, ensure_ascii=False))
    raise SystemExit(int(any(row["status"] == "fail"
                             for group in output.values() for row in group)))
