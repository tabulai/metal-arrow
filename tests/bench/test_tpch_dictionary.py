"""Test Q16 dictionary remapping without downloading TPC-H data or engines."""

from pathlib import Path
import tempfile
import unittest

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from bench.tpch.metal_q16 import _ordered_codes
from metal_arrow import parquet as mp


class OrderedDictionaryTests(unittest.TestCase):
    def test_dbgen_writer_predicates(self):
        # DuckDB's V1 files can encode an entire row group with one page
        # of dictionary indices and no per-page encoding statistics.
        if not mp.native_available():
            self.skipTest("native Parquet reader is unavailable")
        try:
            import duckdb
        except ImportError:
            self.skipTest("requires the benchmark's DuckDB writer")
        with tempfile.TemporaryDirectory() as directory, duckdb.connect() as con:
            path = Path(directory) / "categories.parquet"
            con.execute("""
                COPY (SELECT label AS code, label AS included FROM (
                    SELECT CASE i % 3 WHEN 0 THEN 'A' WHEN 1 THEN 'N' ELSE 'R' END AS label
                    FROM range(131089) t(i)
                )) TO ? (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 65536)
            """, [str(path)])
            labels = pq.read_table(path)["code"]
            result = mp.read_parquet(path, engine="native", transforms={
                "code": mp.index_in(["R", "A"]), "included": mp.equal("N")
            }).to_arrow()
            result.validate(full=True)
            self.assertEqual(result["code"], pc.index_in(labels, value_set=pa.array(["R", "A"])))
            self.assertEqual(result["included"], pc.equal(labels, "N"))

    def test_order_is_global_and_excluded_codes_follow_valid_labels(self):
        for words in (["z", "a", "bad-2"], ["bad-1", "bad-2"], ["a", "z"]):
            chunks = [pa.array(labels).dictionary_encode() for labels in (words, words[::-1], words[1:])]
            column = pa.chunked_array(chunks)
            allowed, codes = _ordered_codes(column, lambda a: pc.starts_with(a, "bad-"))
            self.assertEqual(allowed.to_pylist(), sorted(w for w in words if not w.startswith("bad-")))
            for code, label in zip(codes.to_pylist(), column.to_pylist(), strict=True):
                if label.startswith("bad-"):
                    self.assertGreaterEqual(code, len(allowed))
                else:
                    self.assertEqual(allowed[code].as_py(), label)
