"""Numeric V1 dictionary pages, including the dbgen writer's layout."""

from pathlib import Path
import tempfile
import unittest

from metal_arrow import parquet as mp


class NumericPageTests(unittest.TestCase):
    def setUp(self):
        if not mp.native_available():
            self.skipTest("native Parquet reader is unavailable")
        try:
            import duckdb
        except ImportError:
            self.skipTest("requires the benchmark's DuckDB writer")
        self.db = duckdb.connect(config={"threads": 1})
        self.addCleanup(self.db.close)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "numbers.parquet"

    def write(self, columns):
        self.db.execute(
            f"COPY (SELECT {columns} FROM range(131057) t(i)) TO ? "
            "(FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 65536)",
            [str(self.path)],
        )

    def test_widths_runs_and_tails(self):
        # Vary dictionary widths and mix bit-packed literals with runs large
        # enough to have multibyte lengths. End with an incomplete group of 8.
        widths = [f"((i % {2**j + 1}) - 1000)::INTEGER AS k{j}" for j in range(13)]
        self.write(", ".join(widths + [
            "(CASE WHEN i % 999 < 200 THEN -1 ELSE (i % 7) + 5000000000 END)::BIGINT AS runs",
            "DATE '1968-01-01' + (i % 2500)::INTEGER AS shipped",
            "((i % 50) - 25)::DECIMAL(15, 2) AS qty",
            "((i % 11) * 0.01)::DECIMAL(15, 2) AS discount",
        ]))
        transforms = {"shipped": mp.date_days(), "qty": mp.whole(2), "discount": mp.unscaled(2)}
        got = mp.read_parquet(self.path, transforms=transforms, engine="native").to_arrow()
        expected = mp.read_parquet(self.path, transforms=transforms, engine="pyarrow").to_arrow()
        got.validate(full=True)
        self.assertTrue(got.equals(expected))

    def test_late_fraction_and_null(self):
        self.write("CASE WHEN i = 131056 THEN NULL ELSE i % 50 END AS n,"
                   "(CASE WHEN i = 131056 THEN 0.01 ELSE i % 50 END)::DECIMAL(15, 2) AS qty")
        with self.assertRaises(ValueError):
            mp.read_parquet(self.path, ["qty"], transforms={"qty": mp.whole(2)}, engine="native")
        with self.assertRaises(NotImplementedError):
            mp.read_parquet(self.path, ["n"], engine="native")
        expected = mp.read_parquet(self.path, ["n"], engine="pyarrow").to_arrow()
        self.assertTrue(mp.read_parquet(self.path, ["n"]).to_arrow().equals(expected))
