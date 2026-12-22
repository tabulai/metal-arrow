"""Projected Parquet reads into resident Metal Arrow tables."""

from decimal import Decimal
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import metal_arrow as ma
from metal_arrow import parquet as mp


class ParquetScanTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "data.parquet"

    def check_scan(self, engine, *, dictionary, nullable=False):
        # Dictionary order changes across groups. Group boundaries split
        # bitmap bytes, and the final group contains just one row.
        strings = ["", "é", "pre\0fix", "pre", "xé", "éa", "pre\0fix", "❄", "a.b\nbc", "a.bc"]
        indices = [None if nullable and i in (0, 10, 11, 33) else i for i in range(34)]
        text = pa.array([None if i is None else strings[i % len(strings)] for i in indices])
        labels = ["é", "pre\0fix", ""]
        options = pa.array(labels)
        # One code point: "éa" and "é" share a lead, "❄" is multi-byte and
        # misses, and "" is shorter than the prefix and misses.
        leads = pa.array(["é", "p", "x"])
        predicates = {
            "equals": (mp.equal("pre\0fix"), pc.equal(text, "pre\0fix")),
            "member": (mp.is_in(labels), pc.is_in(text, value_set=options)),
            "code": (mp.index_in(labels), pc.index_in(text, value_set=options)),
            "lead": (mp.index_in(leads.to_pylist(), prefix=1),
                     pc.index_in(pc.utf8_slice_codeunits(text, 0, 1), value_set=leads)),
            "prefix": (mp.starts_with("pre"), pc.starts_with(text, "pre")),
            "suffix": (mp.ends_with("é"), pc.ends_with(text, "é")),
            "contains": (mp.contains("\0f"), pc.match_substring(text, "\0f")),
            "ordered": (mp.contains_in_order("a.b", "bc"), pc.match_substring_regex(text, r"(?s)a\.b.*bc")),
        }
        cents = [None if i is None else (-1)**i * (10**18 - i - 1) for i in indices]
        units = [None if i is None else i - 17 for i in indices]
        # Spread dates over roughly 9,000 years in both directions from 1970.
        spread = [None if i is None else i * 104729 - 1700000 for i in indices]
        source = pa.table({
            "ignored": text,
            "id": pa.array(indices, pa.int64()),
            "days": pa.array(units, pa.date32()),
            "born": pa.array(spread, pa.date32()),
            "qty": pa.array(units, pa.decimal128(15, 2)),
            "amount": pa.array([Decimal(v).scaleb(-2) if v is not None else None for v in cents],
                               pa.decimal128(18, 2)),
            "key": pa.array(units, pa.int32()),
            **dict.fromkeys(predicates, text),
        })
        pq.write_table(source, self.path, row_group_size=11, use_dictionary=dictionary,
                       store_decimal_as_integer=True, compression="zstd")
        expected = pa.table({
            "key": source["key"], "amount": pa.array(cents, pa.int64()),
            "qty": pa.array(units, pa.int64()), "days": source["key"], "id": source["id"],
            "born": pc.cast(pc.year(source["born"]), pa.int32()),
            **{name: pair[1] for name, pair in predicates.items()},
        })
        transforms = {
            "amount": mp.unscaled(scale=2), "qty": mp.whole(scale=2), "days": mp.date_days(),
            "born": mp.year(),
            **{name: pair[0] for name, pair in predicates.items()},
        }
        got = ma.read_parquet(self.path, expected.column_names, transforms=transforms, engine=engine)
        self.assertIsInstance(got, ma.Table)
        result = got.to_arrow()
        result.validate(full=True)
        self.assertEqual(result.column_names, expected.column_names)
        for name in expected.column_names:
            self.assertEqual(result[name], expected[name], name)

    def test_scan_routes(self):
        for engine in ("auto", "pyarrow"):
            for dictionary in (False, True):
                with self.subTest(engine=engine, dictionary=dictionary):
                    self.check_scan(engine, dictionary=dictionary)

    def test_native_scan_when_available(self):
        if not mp.native_available():
            self.skipTest("Native Parquet reader unavailable")
        for dictionary in (False, True):
            with self.subTest(dictionary=dictionary):
                self.check_scan("native", dictionary=dictionary)

    def test_ordered_literals_at_vector_and_row_boundaries(self):
        if not mp.native_available():
            self.skipTest("Native Parquet reader unavailable")
        first, second = "a.b\0", "bé?"
        # Exercise every possible alignment, partial tails and the middle
        # of long rows where neither edge contains a possible match.
        rows = ["", "abab", "ababa", "ababab", "a.b!bé?", second + first]
        for i in range(161):
            pad = "x" * i
            rows.extend((pad + first + second, first + pad + second, first + "\n" + second + pad,
                         pad + first + pad + second + pad, pad + first, second + pad,
                         pad + "a.bX" + second, first + "bé!" + pad))
        for dictionary in (False, True):
            pq.write_table(pa.table({"text": rows}), self.path, row_group_size=127,
                           use_dictionary=dictionary, compression="zstd")
            for a, b in ((first, second), ("aba", "aba"), ("a", "b"), ("", second), (first, ""), ("", "")):
                with self.subTest(dictionary=dictionary, a=a, b=b):
                    result = ma.read_parquet(self.path, transforms={"text": mp.contains_in_order(a, b)},
                                             engine="native").to_arrow()
                    expected = [a in text and b in text[text.index(a) + len(a):] for text in rows]
                    self.assertEqual(result["text"].to_pylist(), expected)

    def test_year_boundaries(self):
        from datetime import date, timedelta
        epoch = date(1970, 1, 1)

        def reference(days):
            # 146,097 days are exactly 400 Gregorian years, so reduce any
            # date32 value into a range Python's date type can represent.
            cycles, rest = divmod(days, 146097)
            return (epoch + timedelta(days=rest)).year + 400 * cycles

        edges = [date(1, 1, 1), date(1600, 2, 29), date(1899, 12, 31), date(1900, 3, 1),
                 date(1969, 12, 31), date(1970, 1, 1), date(2000, 2, 29), date(2000, 12, 31),
                 date(2001, 1, 1), date(2100, 2, 28), date(9999, 12, 31)]
        days = [(d - epoch).days for d in edges] + [-2**31, -2**31 + 1, 2**31 - 2, 2**31 - 1]
        src = pa.table({"day": pa.array(days, pa.date32())})
        expected = [reference(d) for d in days]
        self.assertEqual(expected[:len(edges)], [d.year for d in edges])
        engines = ("native", "pyarrow") if mp.native_available() else ("pyarrow",)
        for dictionary in (False, True):
            pq.write_table(src, self.path, row_group_size=4, use_dictionary=dictionary)
            for engine in engines:
                with self.subTest(dictionary=dictionary, engine=engine):
                    got = ma.read_parquet(self.path, transforms={"day": mp.year()}, engine=engine).to_arrow()
                    self.assertEqual(got["day"].type, pa.int32())
                    self.assertEqual(got["day"].to_pylist(), expected)

    def test_fused_reader_transforms_with_plain_numeric_frames(self):
        # The numeric chunks can go directly to the result while labels and
        # dates use the regular reader. Neighbouring groups share bitmap bytes.
        n = 65538
        days = [-2**31, 0, 2**31 - 1] * (n // 3)
        src = pa.table({
            "id": pa.array(range(n), pa.int64()),
            "text": ["éx", "x", "other"] * (n // 3),
            "day": pa.array(days, pa.date32()),
        })
        transforms = {"text": mp.prefix_index_in(2, ["é", "éx", "x"]), "day": mp.date_year()}
        expected = pa.table({
            "id": src["id"],
            "text": pa.array([1, 2, None] * (n // 3), pa.int32()),
            "day": pa.array([-5877641, 1970, 5881580] * (n // 3), pa.int32()),
        })
        for dictionary in ([], ["text", "day"]):
            pq.write_table(src, self.path, compression="zstd", data_page_version="1.0",
                           row_group_size=4099, use_dictionary=dictionary)
            for engine in (("native", "pyarrow") if mp.native_available() else ("pyarrow",)):
                with self.subTest(dictionary=dictionary, engine=engine):
                    actual = ma.read_parquet(self.path, transforms=transforms, engine=engine).to_arrow()
                    actual.validate(full=True)
                    self.assertTrue(actual.equals(expected))

    def test_prefix_validation(self):
        for prefix in (0, -1, 2**31, 1.5, True):
            with self.subTest(prefix=prefix), self.assertRaises(ValueError):
                mp.index_in(["a"], prefix=prefix)

    def test_nullable_scan(self):
        self.check_scan("auto", dictionary=True, nullable=True)

    def test_dataset_uses_direct_projection_and_preserves_pushdown(self):
        if not mp.native_available():
            self.skipTest("Native Parquet reader unavailable")
        src = pa.table({"id": [4, 1, 2], "unused": ["q", "r", "s"]}, metadata={"source": "fixture"})
        pq.write_table(src, self.path, row_group_size=1)
        ds = ma.dataset(self.path)
        with patch.object(mp, "read_parquet", wraps=mp.read_parquet) as scan:
            projection = ds.select("id").to_arrow()
            self.assertTrue(projection.equals(src.select(["id"]), check_metadata=True))
            self.assertEqual(scan.call_count, 1)
            self.assertEqual(scan.call_args.args[1], ["id"])
            self.assertEqual(scan.call_args.kwargs["engine"], "native")
            filtered = ds.filter(ma.col("id") > 1).select("id")
            self.assertIsNotNone(filtered.pushdown_filter)
            self.assertEqual(filtered.to_arrow()["id"].to_pylist(), [4, 2])
            self.assertEqual(scan.call_count, 1)

    def test_empty_input_and_large_membership(self):
        for strings in ([], ["z", "11", "81", "42"]):
            src = pa.table({"label": pa.array(strings, pa.string())})
            pq.write_table(src, self.path)
            for size in (0, 3, 100):
                labels = ["z", "z"] + list(map(str, range(size)))
                got = ma.read_parquet(self.path, transforms={"label": mp.index_in(labels)}).to_arrow()
                got.validate(full=True)
                self.assertEqual(got["label"], pc.index_in(src["label"], value_set=pa.array(labels)))

    def test_multiple_pages_and_dictionary_fallback(self):
        # Exceed the dictionary budget partway through a group. Keep several
        # pages per group and cross both numeric and string batch boundaries.
        numbers = list(range(40003))
        labels = ["red" if v % 3 else f"label-{v}" for v in numbers]
        source = pa.table({"k": numbers, "label": labels, "member": labels})
        pq.write_table(source, self.path, row_group_size=17003, dictionary_pagesize_limit=2048,
                       write_batch_size=256, data_page_size=4096, data_page_version="2.0")
        mapping = {"label": mp.index_in(["red", "label-30000"]), "member": mp.ends_with("9")}
        actual = ma.read_parquet(self.path, transforms=mapping,
                                 engine="native" if mp.native_available() else "auto").to_arrow()
        expected = ma.read_parquet(self.path, transforms=mapping, engine="pyarrow").to_arrow()
        self.assertTrue(actual.equals(expected, check_metadata=True))
        self.assertEqual(actual["k"].to_pylist(), numbers)

    def test_late_null_without_statistics_retries_entire_projection(self):
        src = pa.table({"id": list(range(37)), "n": list(range(36)) + [None]})
        pq.write_table(src, self.path, row_group_size=7, write_statistics=False)
        with self.assertRaises(NotImplementedError):
            ma.read_parquet(self.path, engine="native")
        self.assertTrue(ma.read_parquet(self.path).to_arrow().equals(src))

    def test_untransformed_decimal_keeps_its_scale(self):
        src = pa.table({"cents": pa.array([Decimal("-2.30")], pa.decimal128(12, 2))})
        pq.write_table(src, self.path, store_decimal_as_integer=True)
        self.assertTrue(ma.read_parquet(self.path).to_arrow().equals(src))

    def test_decimal_storage_and_exactness(self):
        for precision in (9, 15, 18, 19):
            src = pa.table({"price": pa.array([Decimal("-1.01")], pa.decimal128(precision, 2))})
            # Exercise physical INT32, INT64 and fixed-length byte array decimals.
            pq.write_table(src, self.path, store_decimal_as_integer=precision <= 15)
            for engine in ("auto", "pyarrow"):
                with self.subTest(precision=precision, engine=engine):
                    def scan(transform):
                        return ma.read_parquet(self.path, transforms={"price": transform}, engine=engine)

                    with self.assertRaises(ValueError):
                        scan(mp.unscaled(scale=1))
                    with self.assertRaises(ValueError):
                        scan(mp.whole(scale=2))
                    if precision > 18:
                        with self.assertRaises(ValueError):
                            scan(mp.unscaled(scale=2))
                    else:
                        self.assertEqual(scan(mp.unscaled(scale=2)).to_arrow()["price"].to_pylist(), [-101])

    def test_projection_validation(self):
        source = pa.table({"key": [1, 2], "label": ["a", "b"]})
        pq.write_table(source, self.path)
        self.assertTrue(ma.read_parquet(self.path).to_arrow().equals(source))
        for columns, transforms in ((["missing"], {}), (["key", "key"], {}),
                                    (["key"], {"label": mp.equal("a")})):
            with self.subTest(columns=columns), self.assertRaises(ValueError):
                ma.read_parquet(self.path, columns, transforms=transforms)
