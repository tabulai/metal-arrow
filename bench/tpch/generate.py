"""Create the same DuckDB dbgen tables and Parquet layout for every engine."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile

import duckdb
import pyarrow.parquet as pq


def generate(root, sf):
    root.mkdir(parents=True, exist_ok=True)
    answers = root / "answers"
    answers.mkdir(exist_ok=True)
    with ExitStack() as stack:
        config = {"threads": 16}
        database = ":memory:"
        if sf == 100:
            # Keep dbgen tables on the output volume until the independent
            # reference answers are complete. Close DuckDB before cleanup.
            stage = stack.enter_context(tempfile.TemporaryDirectory(dir=root))
            database = str(Path(stage) / "staging.db")
            config["memory_limit"] = "68GiB"
        db = stack.enter_context(duckdb.connect(database, config=config))
        db.execute("LOAD tpch")
        db.execute("SET enable_progress_bar=false")
        db.execute("CALL dbgen(sf=?)", [sf])
        queries = dict(db.sql("SELECT query_nr, query FROM tpch_queries() ORDER BY 1").fetchall())
        (root / "queries.json").write_text(json.dumps(queries, indent=2))
        sizes = {}
        for table, in db.sql("SHOW TABLES").fetchall():
            sizes[table] = db.table(table).count("*").fetchone()[0]
            db.execute(f"COPY {table} TO ? (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 65536)",
                       [str(root / f"{table}.parquet")])
            print(table, sizes[table], flush=True)
        for n, sql in queries.items():
            result = db.sql(sql).to_arrow_table()
            pq.write_table(result, answers / f"{n:02d}.parquet")
            print(f"Q{n:02d} {len(result)} rows", flush=True)
        (root / "manifest.json").write_text(json.dumps(
            {"scale": sf, "duckdb": duckdb.__version__, "rows": sizes}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--sf", type=int, choices=(1, 10, 100), default=1)
    args = parser.parse_args()
    generate(args.root, args.sf)
