"""Run with python -I tests/check_parquet_wheel.py after installing the wheel.

Use --expect-fallback with a PyArrow ABI the wheel does not provide.
This is a release check, separate from source-tree test discovery.
"""

import argparse
from decimal import Decimal
from importlib.metadata import distribution
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

import metal_arrow as ma
from metal_arrow import parquet as mp


class InstalledParquet(unittest.TestCase):
    expect_fallback = False

    def test_packaged_libraries(self):
        dist = distribution("metal-arrow")
        files = {Path(entry.locate()).resolve() for entry in dist.files}
        self.assertEqual(ma.__version__, dist.version)
        self.assertIn(Path(ma.__file__).resolve(), files)
        core = ma.get_context().lib
        self.assertIn(Path(core._name).resolve(), files, "unset MA_LIBRARY and MA_S1_LIBRARY")
        self.assertEqual(mp.native_available(), not self.expect_fallback,
                         f"unexpected reader availability for PyArrow {pa.__version__}")
        if not self.expect_fallback:
            self.assertIn(Path(mp._plugin(core)._name).resolve(), files)

    def test_projected_decimals(self):
        source = pa.table({
            "id": [1, 2, 3],
            "price": pa.array([Decimal("-4.01"), Decimal("0.00"), Decimal("2.50")], pa.decimal128(15, 2)),
        })
        expected = pa.table({"price": [-401, 250]})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sales.parquet"

            def scan(engine):
                return ma.read_parquet(path, ["price"], transforms={"price": mp.unscaled(2)},
                                       filter=ma.col("id") != 2, engine=engine).to_arrow()

            for options in ({}, {"compression": "zstd", "use_dictionary": False}):
                with self.subTest(options=options):
                    pq.write_table(source, path, **options)
                    self.assertTrue(scan("pyarrow").equals(expected))
                    if self.expect_fallback:
                        with self.assertRaises(NotImplementedError):
                            scan("native")
                        self.assertTrue(scan("auto").equals(expected))
                    else:
                        self.assertTrue(scan("native").equals(expected))
                        with patch.object(pq, "ParquetFile", side_effect=AssertionError("unexpected fallback")):
                            self.assertTrue(scan("auto").equals(expected))

    def test_nulls_fall_back(self):
        source = pa.table({"id": [1, None, 3]})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nullable.parquet"
            pq.write_table(source, path)
            with self.assertRaises(NotImplementedError):
                ma.read_parquet(path, engine="native")
            self.assertTrue(ma.read_parquet(path).to_arrow().equals(source))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expect-fallback", action="store_true")
    InstalledParquet.expect_fallback = parser.parse_args().expect_fallback
    unittest.main(argv=[__file__], verbosity=2)
