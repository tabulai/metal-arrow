"""Generate and validate the pinned, unsorted no-NA H2O join fixtures.

Download the unchanged upstream scripts into a fresh data directory first:

    curl -fSLo "$DATA/join-datagen.R" https://raw.githubusercontent.com/duckdblabs/db-benchmark/2f05a6fca95116ab65e9cf8af53f9dc144a8023f/_data/join-datagen.R
    curl -fSLo "$DATA/join-pandas.py" https://raw.githubusercontent.com/duckdblabs/db-benchmark/2f05a6fca95116ab65e9cf8af53f9dc144a8023f/pandas/join-pandas.py
    python -m bench.h2o_join_input --directory "$DATA" --rows 10000000 --generate
    python -m bench.h2o_join_input --directory "$DATA" --rows 100000000 --generate

Use --r-library for an isolated installed data.table package. Omit --generate
to validate and convert existing canonical CSVs. Full row/string-key checks
and the CSV-to-Feather conversion use bounded batches. The largest key bitmap
is 1.1 bytes per left row. Manifests record all input and output digests.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as csv
import pyarrow.ipc as ipc

from bench.h2o_input import sha256


REVISION = "2f05a6fca95116ab65e9cf8af53f9dc144a8023f"
GENERATOR_SHA = "d59ddc78df4d6114ccc784fa8a3f9678b1977cfd83680767357877fa062dab9d"
QUERIES_SHA = "ec3fe4c078288579ea6e5256705638d39a4d4ee5c3ad64cfa5d0dcf4f9d4e63d"
OUTPUTS = {
    "j1": ["id1", "id2", "id3", "id4_x", "id5", "id6", "v1", "id4_y", "v2"],
    "j2": ["id1_x", "id2", "id3", "id4_x", "id5_x", "id6", "v1", "id1_y", "id4_y", "id5_y", "v2"],
    "j3": ["id1_x", "id2", "id3", "id4_x", "id5_x", "id6", "v1", "id1_y", "id4_y", "id5_y", "v2"],
    "j4": ["id1_x", "id2_x", "id3", "id4_x", "id5", "id6", "v1", "id1_y", "id2_y", "id4_y", "v2"],
    "j5": ["id1_x", "id2_x", "id3", "id4_x", "id5_x", "id6_x", "v1", "id1_y", "id2_y", "id4_y", "id5_y", "id6_y", "v2"],
}


def specifications(rows, directory):
    scale = "1e7" if rows == 10_000_000 else "1e8"
    small, medium = rows // 1_000_000, rows // 1000
    sizes = {"left": rows, "small": small, "medium": medium, "big": rows}
    names = {"left": "NA", "small": f"1e{len(str(small))-1}",
             "medium": f"1e{len(str(medium))-1}", "big": scale}
    result = {}
    for role, count in sizes.items():
        number = 1 if role == "small" else 2 if role == "medium" else 3
        ids = [f"id{i}" for i in range(1, number + 1)]
        labels = [f"id{i+3}" for i in range(1, number + 1)]
        measure = "v1" if role == "left" else "v2"
        schema = pa.schema([(k, pa.int32()) for k in ids] +
                           [(k, pa.string()) for k in labels] + [(measure, pa.float64())])
        result[role] = (directory / f"J1_{scale}_{names[role]}_0_0.csv", count, schema)
    return result


def runtime(rscript, env):
    expression = ('library(data.table); setDTthreads(0L); '
                  'cat(R.version.string,as.character(packageVersion("data.table")),'
                  'find.package("data.table"),paste(RNGkind(),collapse=","),'
                  'getDTthreads(),sep="\n")')
    lines = subprocess.check_output([rscript, "--vanilla", "-e", expression], env=env, text=True).splitlines()
    r_version, version, package, rng, threads = lines
    binaries = {str(p): sha256(p) for p in Path(package).rglob("*.so")}
    return {"r_version": r_version, "data_table_version": version, "data_table_package": package,
            "data_table_binaries_sha256": binaries, "rng_kind": rng, "data_table_threads": int(threads)}


def convert(source, expected_rows, schema, cardinalities, membership=None):
    ids = [name for name in schema.names if name.startswith("id") and int(name[2:]) <= 3]
    seen = {name: np.zeros(cardinalities[name] * 11 // 10 + 1, dtype=bool) for name in ids}
    matches = {name: 0 for name in membership} if membership else {}
    ranges = {name: [None, None] for name in ids}
    count = batches = 0
    target = source.with_suffix(".feather")
    fd, temporary = tempfile.mkstemp(dir=target.parent, prefix=target.name + ".", suffix=".partial")
    os.close(fd)
    staging = Path(temporary)
    try:
        with csv.open_csv(source, read_options=csv.ReadOptions(block_size=64 * 1024 * 1024),
                          convert_options=csv.ConvertOptions(column_types=schema, strings_can_be_null=True)) as reader:
            if reader.schema != schema:
                raise ValueError(f"Unexpected CSV columns or types for {source.name}: {reader.schema}")
            with ipc.new_file(staging, schema) as writer:
                for batch in reader:
                    if any(col.null_count for col in batch.columns):
                        raise ValueError(f"Missing input value in no-NA fixture {source.name}")
                    for name in ids:
                        col = batch.column(schema.get_field_index(name))
                        values = col.to_numpy()
                        lo, hi = int(values.min()), int(values.max())
                        if lo < 1 or hi >= len(seen[name]):
                            raise ValueError(f"Invalid generated key domain for {source.name}.{name}")
                        seen[name][values] = True
                        previous = ranges[name]
                        ranges[name] = [lo if previous[0] is None else min(lo, previous[0]),
                                        hi if previous[1] is None else max(hi, previous[1])]
                        label = batch.column(schema.get_field_index(f"id{int(name[2:])+3}"))
                        expected = pc.binary_join_element_wise(pa.scalar("id"), pc.cast(col, pa.string()), pa.scalar(""))
                        if not pc.all(pc.equal(label, expected)).as_py():
                            raise ValueError(f"String key differs from integer key for {source.name}.{name}")
                        if membership is not None:
                            matches[name] += int(np.count_nonzero(membership[name][values]))
                    payload = batch.column(len(schema) - 1).to_numpy()
                    if not np.isfinite(payload).all() or payload.min() < 0 or payload.max() > 100:
                        raise ValueError(f"Unexpected numeric payload in {source.name}")
                    writer.write_batch(batch)
                    count += batch.num_rows
                    batches += 1
        if count != expected_rows:
            raise ValueError(f"Expected {expected_rows} rows in {source.name}, found {count}")
        distinct = {name: int(np.count_nonzero(bitmap)) for name, bitmap in seen.items()}
        if any(distinct[name] != cardinalities[name] for name in ids):
            raise ValueError(f"Unexpected distinct keys in {source.name}: {distinct}")
        staging.replace(target)
    finally:
        staging.unlink(missing_ok=True)
    info = {"csv": str(source), "csv_sha256": sha256(source), "feather": str(target),
            "feather_sha256": sha256(target), "rows": count, "record_batches": batches,
            "columns": [{"name": f.name, "type": str(f.type)} for f in schema],
            "distinct_keys": distinct, "key_ranges": ranges, "null_values": 0,
            "string_keys_match_integer_keys": True}
    return info, seen, matches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--rows", type=int, choices=(10_000_000, 100_000_000), required=True)
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--r-library", type=Path)
    args = parser.parse_args()
    directory = args.directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / "join-datagen.R"
    queries = directory / "join-pandas.py"
    if sha256(source) != GENERATOR_SHA or sha256(queries) != QUERIES_SHA:
        raise ValueError("Expected unchanged upstream join generator and pandas query definitions")
    env = os.environ.copy()
    if args.r_library:
        env["R_LIBS_USER"] = str(args.r_library.resolve(strict=True))
    tier = "10m" if args.rows == 10_000_000 else "100m"
    spec = specifications(args.rows, directory)
    scale = "1e7" if tier == "10m" else "1e8"
    command = [args.rscript, "--vanilla", str(source), scale, "0", "0", "0"]
    identity = runtime(args.rscript, env)
    generation = {"path": str(source), "sha256": GENERATOR_SHA, "command": command, "seed": 108, **identity}
    started = time.perf_counter()
    if args.generate:
        if any(p.exists() for p, _, _ in spec.values()):
            raise FileExistsError("Generation requires absent canonical CSV paths; omit --generate to convert existing inputs")
        generation["started_at_utc"] = datetime.now(timezone.utc).isoformat()
        with tempfile.TemporaryDirectory(dir=directory, prefix=f"generate-{tier}-") as temporary:
            with (directory / f"{tier}-generation.log").open("w") as log:
                subprocess.run(command, cwd=temporary, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            paths = [(Path(temporary) / p.name, p) for p, _, _ in spec.values()]
            if not all(p.is_file() for p, _ in paths):
                raise ValueError("Upstream generator did not produce all four inputs")
            for src, dest in paths:
                src.replace(dest)
        generation["elapsed_seconds"] = time.perf_counter() - started
        generation["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        print(f"{tier}: generated all four canonical CSVs", flush=True)
    else:
        generation["generated_in_this_invocation"] = False
    cardinalities = {"id1": args.rows // 1_000_000, "id2": args.rows // 1000, "id3": args.rows}
    tables, right_sets = {}, {}
    for role, key in (("small", "id1"), ("medium", "id2"), ("big", "id3")):
        path, n, schema = spec[role]
        tables[role], seen, _ = convert(path, n, schema, cardinalities)
        right_sets[key] = seen[key]
        tables[role]["unique_join_key"] = key
        del seen
        print(f"{tier}: validated {role} ({n:,} rows)", flush=True)
    path, n, schema = spec["left"]
    tables["left"], left_seen, matches = convert(path, n, schema, cardinalities, right_sets)
    common = {key: int(np.count_nonzero(left_seen[key] & right_sets[key])) for key in right_sets}
    if any(common[key] != cardinalities[key] * 9 // 10 for key in common):
        raise ValueError(f"Unexpected common key domains: {common}")
    if matches["id3"] != args.rows * 9 // 10:
        raise ValueError("Expected exactly 90% matches for the unique large keys")
    workloads = {}
    for name, right, key, how in (("j1", "small", "id1", "inner"), ("j2", "medium", "id2", "inner"),
                                   ("j3", "medium", "id2", "left"), ("j4", "medium", "id5", "inner"),
                                   ("j5", "big", "id3", "inner")):
        matched = matches["id2" if key == "id5" else key]
        outrows = args.rows if how == "left" else matched
        workloads[name] = {"right": right, "key": key, "how": how, "matched_rows": matched,
                           "output_rows": outrows, "output_columns": OUTPUTS[name],
                           "null_right_rows": args.rows - matched if how == "left" else 0}
    result = {"tier": tier, "input_rows": args.rows, "upstream_commit": REVISION, "generator": generation,
              "query_definition": {"path": str(queries), "sha256": QUERIES_SHA}, "tables": tables,
              "queries": workloads, "common_distinct_keys": common, "pyarrow": pa.__version__,
              "numpy": np.__version__, "elapsed_seconds": time.perf_counter() - started}
    manifest = directory / f"{tier}-manifest.json"
    temporary = manifest.with_suffix(".partial")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(manifest)
    print(json.dumps({"manifest": str(manifest), "sha256": sha256(manifest), "outputs": workloads}, indent=2), flush=True)


if __name__ == "__main__":
    main()
