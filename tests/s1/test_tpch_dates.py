"""Fused TPC-H plans that compare date columns row by row (Q4, Q12, Q21) on random dates."""

from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path
import random
import tempfile
import unittest

import pyarrow as pa

import metal_arrow as ma
from metal_arrow import _tpch_fused as tf
from metal_arrow.parquet import _plugin
from test_tpch_fused_routes import _write

EPOCH = date(1970, 1, 1)
PRIORITIES = ["1-URGENT", "2-HIGH", "3-MEDIUM", "4-NOT SPECIFIED", "5-LOW"]
MODES = ["AIR", "FOB", "MAIL", "RAIL", "SHIP"]
SUPPLIERS = 7
DATES = ("l_shipdate", "l_commitdate", "l_receiptdate")


def _days(day):
    return (day - EPOCH).days


class DateColumnTests(unittest.TestCase):
    def setUp(self):
        ctx = ma.get_context()
        if not ctx.metal or not hasattr(_plugin(ctx.lib), "metal_arrow_tpch_q04"):
            self.skipTest("requires the Metal TPC-H fused routes")
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        _write(self.root / "nation.parquet", pa.table({"n_nationkey": [1, 2], "n_name": ["FRANCE", "GERMANY"]}))
        _write(self.root / "supplier.parquet", pa.table({
            "s_suppkey": range(1, SUPPLIERS + 1),
            "s_nationkey": [1 + key % 2 for key in range(1, SUPPLIERS + 1)],
            "s_name": [f"S{key}" for key in range(1, SUPPLIERS + 1)],
        }))

    def make(self, seed, start, days, rows=700, *, dictionary=(), group=97):
        """Random orders and lines whose dates start at `start` and span up to `days` days."""
        rng = random.Random(seed)
        self.start, self.days = start, days
        def some_day():
            return start + timedelta(rng.randrange(days))
        self.orders = {key: (some_day(), rng.choice(PRIORITIES), rng.choice("FO")) for key in range(1, rows // 3)}
        near = [some_day() for _ in range(12)]  # so that dates are often equal
        self.lines = sorted((rng.choice(list(self.orders)), rng.randint(1, SUPPLIERS), rng.choice(MODES),
                             *(rng.choice(near) if rng.random() < 0.5 else some_day() for _ in DATES))
                            for _ in range(rows))
        self.write(dictionary, group)

    def write(self, dictionary=(), group=97):
        keys = list(self.orders)
        _write(self.root / "orders.parquet", pa.table({
            "o_orderkey": keys,
            "o_orderdate": [self.orders[key][0] for key in keys],
            "o_orderpriority": [self.orders[key][1] for key in keys],
            "o_orderstatus": [self.orders[key][2] for key in keys],
        }), row_group_size=group // 2, use_dictionary=["o_orderdate", "o_orderpriority", "o_orderstatus"])
        names = ("l_orderkey", "l_suppkey", "l_shipmode", *DATES)
        _write(self.root / "lineitem.parquet", pa.table(dict(zip(names, map(list, zip(*self.lines))))),
               row_group_size=group, use_dictionary=["l_shipmode", *dictionary])

    def expected_q04(self, first, last):
        late = {line[0] for line in self.lines if line[4] < line[5]}
        counts = Counter(priority for key, (day, priority, _) in self.orders.items() if first <= day < last and key in late)
        return {"o_orderpriority": sorted(counts), "order_count": [counts[p] for p in sorted(counts)]}

    def expected_q12(self, first, last):
        high, low = Counter(), Counter()
        for key, _, mode, shipped, committed, received in self.lines:
            if mode in ("MAIL", "SHIP") and shipped < committed < received and first <= received < last:
                (high if self.orders[key][1] in PRIORITIES[:2] else low)[mode] += 1
        modes = sorted(high.keys() | low.keys())
        return {"l_shipmode": modes, "high_line_count": [high[m] for m in modes], "low_line_count": [low[m] for m in modes]}

    def expected_q21(self, nation):
        suppliers, late, waiting = defaultdict(set), defaultdict(set), Counter()
        for key, supplier, _, _, committed, received in self.lines:
            suppliers[key].add(supplier)
            if committed < received:
                late[key].add(supplier)
        for key, supplier, _, _, committed, received in self.lines:
            if (committed < received and self.orders[key][2] == "F" and 1 + supplier % 2 == nation
                    and len(suppliers[key]) > 1 and late[key] == {supplier}):
                waiting[f"S{supplier}"] += 1
        rows = sorted(waiting.items(), key=lambda row: (-row[1], row[0]))
        return {"s_name": [name for name, _ in rows], "numwait": [count for _, count in rows]}

    def check(self):
        first, last = (self.start + timedelta(self.days * k // 4) for k in (1, 3))
        for name, result, expected in (
                ("q04", tf.try_tpch_q04(self.root, _days(first), _days(last), PRIORITIES), self.expected_q04(first, last)),
                ("q12", tf.try_tpch_q12(self.root, "MAIL", "SHIP", _days(first), _days(last)), self.expected_q12(first, last)),
                ("q21", tf.try_tpch_q21(self.root, "FRANCE"), self.expected_q21(1))):
            with self.subTest(name):
                self.assertIsNotNone(result, "unexpected fallback to the general plan")
                self.assertEqual(result.to_pydict(), expected)
                self.assertTrue(any(expected.values()), "the test data selects nothing")

    def test_encodings(self):
        # Each row group's columns may have dictionaries, or not, or only some of them.
        for seed, dictionary in enumerate(((), DATES, DATES[:1], DATES[1:2], DATES[2:], DATES[:2], DATES[1:])):
            with self.subTest(dictionary=dictionary):
                self.make(seed, date(1995, 1, 1), 60, dictionary=dictionary)
                self.check()

    def test_before_1970(self):
        self.make(10, date(1969, 12, 1), 60, dictionary=DATES)
        self.check()
        self.make(11, date(1, 1, 1), 50)
        self.check()

    def test_row_group_sizes(self):
        for group in (2, 63, 64, 65, 700):
            with self.subTest(group=group):
                self.make(group, date(1998, 6, 1), 40, dictionary=DATES[1:], group=group)
                self.check()

    def test_ranges(self):
        # The range of receipt dates in Q12 can start or end anywhere around the dates in the file.
        self.make(20, date(1995, 1, 1), 50, dictionary=DATES)
        for first, days in ((-1, 1), (0, 1), (0, 50), (1, 48), (49, 1), (50, 10), (-100_000, 100_010), (-65_530, 65_540),
                            (-65_536, 65_546), (20, 65_516), (20, 65_517), (20, 200_000), (-500_000, 1_000_000), (10, 0)):
            with self.subTest(first=first, days=days):
                bounds = date(1995, 1, 1) + timedelta(first), date(1995, 1, 1) + timedelta(first + days)
                result = tf.try_tpch_q12(self.root, "MAIL", "SHIP", *map(_days, bounds))
                self.assertIsNotNone(result, "unexpected fallback to the general plan")
                self.assertEqual(result.to_pydict(), self.expected_q12(*bounds))

    def test_widest_span(self):
        self.make(12, date(1900, 1, 1), 65_000)
        key, supplier, mode, *_ = self.lines[0]
        early, late = date(1900, 1, 1), date(1900, 1, 1) + timedelta(65_535)
        for received in (early, late):
            self.lines[0] = (key, supplier, mode, early, early, received)
            for dictionary in ((), DATES):
                self.write(dictionary)
                self.check()

    def test_wider_span_declines(self):
        self.make(13, date(1900, 1, 1), 65_000)
        key, supplier, mode, *_ = self.lines[0]
        self.lines[0] = (key, supplier, mode, date(1900, 1, 1), date(1900, 1, 1), date(1900, 1, 1) + timedelta(65_536))
        for dictionary in ((), DATES):
            self.write(dictionary)
            self.assertIsNone(tf.try_tpch_q04(self.root, 0, 1000, PRIORITIES))
            self.assertIsNone(tf.try_tpch_q12(self.root, "MAIL", "SHIP", 0, 1000))
            self.assertIsNone(tf.try_tpch_q21(self.root, "FRANCE"))


if __name__ == "__main__":
    unittest.main()
