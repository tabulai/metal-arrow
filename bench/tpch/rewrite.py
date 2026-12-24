"""Write the tables of a TPC-H folder again, as other programs store them."""

import argparse
import json
from pathlib import Path
import shutil

import pyarrow.parquet as pq


def duckdb(source, path):
    import duckdb
    duckdb.read_parquet(str(source)).write_parquet(str(path))


def duckdb_zstd(source, path):
    import duckdb
    duckdb.read_parquet(str(source)).write_parquet(str(path), compression="zstd")


def polars(source, path):
    import polars
    polars.from_arrow(pq.read_table(source)).write_parquet(path)


def pyarrow(source, path):
    pq.write_table(pq.read_table(source), path, compression="zstd")


def pyarrow_integers(source, path):
    # By default PyArrow stores decimals as fixed-length bytes.
    pq.write_table(pq.read_table(source), path, compression="zstd", store_decimal_as_integer=True)


def pyarrow_snappy(source, path):
    pq.write_table(pq.read_table(source), path)


WRITERS = {"duckdb": duckdb, "duckdb-zstd": duckdb_zstd, "polars": polars, "pyarrow": pyarrow,
           "pyarrow-integers": pyarrow_integers, "pyarrow-snappy": pyarrow_snappy}


def rewrite(source, target, writer):
    manifest = json.loads((source / "manifest.json").read_text())
    target.mkdir(parents=True)
    for table in manifest["rows"]:
        old, new = source / f"{table}.parquet", target / f"{table}.parquet"
        WRITERS[writer](old, new)
        rows = pq.read_table(old)
        if not pq.read_table(new).cast(rows.schema).equals(rows):
            raise ValueError(f"{new} differs from {old}")
        manifest["rewritten_by"] = pq.read_metadata(new).created_by
        print(table, len(rows), flush=True)
    shutil.copytree(source / "answers", target / "answers")
    shutil.copy2(source / "queries.json", target)
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("writer", choices=WRITERS)
    args = parser.parse_args()
    rewrite(args.source, args.target, args.writer)
