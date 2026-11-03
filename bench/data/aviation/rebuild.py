"""Rebuild the frozen subset from separately downloaded, hash-pinned sources.

Usage: python3 bench/data/aviation/rebuild.py RAW_DIRECTORY NEW_OUTPUT_DIRECTORY
No downloads. The output directory must not exist. Requires GeoPandas/Shapely.
"""
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile


def rebuild(raw, output):
    import geopandas as gpd
    from shapely.geometry import MultiPolygon, mapping

    manifest = json.loads(Path(__file__).with_name("manifest.json").read_text())
    for source in manifest["sources"]:
        path = raw / source["name"]
        if path.stat().st_size != source["bytes"]:
            raise ValueError(f"{path}: raw source size differs")
        if hashlib.sha256(path.read_bytes()).hexdigest() != source["sha256"]:
            raise ValueError(f"{path}: raw source SHA256 differs")
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")
    x0, y0, x1, y1 = manifest["bbox_lon_lat"]
    countries = manifest["countries"]
    airports = []
    with (raw / "airports.dat").open(encoding="utf-8", newline="") as handle:
        for i, row in enumerate(csv.reader(handle)):
            if row[3] in countries and x0 <= float(row[7]) <= x1 and y0 <= float(row[6]) <= y1:
                airports.append([i, int(row[0]), row[1], row[2], row[3],
                                 None if row[4] == "\\N" else row[4],
                                 None if row[5] == "\\N" else row[5],
                                 float(row[7]), float(row[6]), int(row[8])])
    ids = {str(row[1]) for row in airports}
    routes = []
    with (raw / "routes.dat").open(encoding="utf-8", newline="") as handle:
        for i, row in enumerate(csv.reader(handle)):
            if row[3] in ids and row[5] in ids:
                routes.append([i, row[0], int(row[3]), int(row[5]), row[6], int(row[7]), row[8]])
    frame = gpd.read_file(raw / "ne_50m_admin_0_countries.zip")
    features = []
    for country in countries:
        row = frame.loc[frame.ADMIN == country].iloc[0]
        parts = list(row.geometry.geoms) if row.geometry.geom_type == "MultiPolygon" else [row.geometry]
        parts = [p for p in parts if x0 <= p.representative_point().x <= x1
                 and y0 <= p.representative_point().y <= y1]
        features.append({"type": "Feature", "properties": {
            "country": country, "adm0_a3": row.ADM0_A3,
            "population_estimate": int(row.POP_EST), "population_year": int(row.POP_YEAR)},
            "geometry": mapping(MultiPolygon(parts))})
    # Validate complete outputs before publishing a new fixture directory.
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary)
        for name, rows in (("airports.csv", airports), ("routes.csv", routes)):
            with (staged / name).open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle, lineterminator="\n")
                writer.writerow(manifest["schemas"][name])
                writer.writerows(rows)
        (staged / "countries.geojson").write_text(json.dumps({
            "type": "FeatureCollection", "features": features}, ensure_ascii=False,
            separators=(",", ":")) + "\n", encoding="utf-8")
        for name, spec in manifest["files"].items():
            data = (staged / name).read_bytes()
            if len(data) != spec["bytes"] or hashlib.sha256(data).hexdigest() != spec["sha256"]:
                raise ValueError(f"{name}: regenerated subset differs from frozen fixture")
        output.mkdir()
        for name in manifest["files"]:
            (output / name).write_bytes((staged / name).read_bytes())


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    rebuild(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
