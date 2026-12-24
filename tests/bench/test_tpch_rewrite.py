"""Rewritten TPC-H tables keep their rows, and their folder has all that the benchmark needs."""

from contextlib import redirect_stdout
from datetime import date
from decimal import Decimal
from importlib.util import find_spec
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench.tpch import rewrite

NEEDS = {"duckdb": "duckdb", "duckdb-zstd": "duckdb", "polars": "polars"}
SCHEMA = pa.schema([("l_orderkey", pa.int64()), ("l_extendedprice", pa.decimal128(15, 2)), ("l_shipdate", pa.date32()), ("l_comment", pa.string())])


class RewriteTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.source, self.target = Path(folder.name) / "sf1", Path(folder.name) / "rewritten"
        (self.source / "answers").mkdir(parents=True)
        self.table = pa.table([[3, 1, 2], [Decimal("901.00"), Decimal("-0.01"), Decimal("12345678.90")], [date(1998, 9, 2)] * 3, ["", "a", "é"]], schema=SCHEMA)
        pq.write_table(self.table, self.source / "lineitem.parquet")
        pq.write_table(self.table.slice(0, 1), self.source / "answers/06.parquet")
        (self.source / "queries.json").write_text("{}")
        self.manifest = {"scale": 1, "rows": {"lineitem": 3}}
        (self.source / "manifest.json").write_text(json.dumps(self.manifest))

    def rewrite(self, writer):
        with redirect_stdout(io.StringIO()):
            rewrite.rewrite(self.source, self.target, writer)

    def test_same_rows_from_every_writer(self):
        for writer in rewrite.WRITERS:
            with self.subTest(writer=writer):
                if writer in NEEDS and not find_spec(NEEDS[writer]):
                    self.skipTest(f"{writer} is not installed")
                self.target = self.target.with_name(writer)
                self.rewrite(writer)
                self.assertEqual(pq.read_table(self.target / "lineitem.parquet").cast(SCHEMA), self.table)
                self.assertEqual({p.relative_to(self.target).as_posix() for p in self.target.rglob("*") if p.is_file()},
                                 {"lineitem.parquet", "answers/06.parquet", "queries.json", "manifest.json"})
                manifest = json.loads((self.target / "manifest.json").read_text())
                self.assertIn({"polars": "Polars", "duckdb": "DuckDB"}.get(NEEDS.get(writer), "arrow"), manifest.pop("rewritten_by"))
                self.assertEqual(manifest, self.manifest)

    def test_changed_rows_are_noticed(self):
        with mock.patch.dict(rewrite.WRITERS, pyarrow=lambda source, path: pq.write_table(self.table.slice(1), path)), \
                self.assertRaisesRegex(ValueError, "differs"):
            self.rewrite("pyarrow")

    def test_existing_folders_stay_as_they_are(self):
        self.target.mkdir()
        with self.assertRaises(FileExistsError):
            self.rewrite("pyarrow")


if __name__ == "__main__":
    unittest.main()
