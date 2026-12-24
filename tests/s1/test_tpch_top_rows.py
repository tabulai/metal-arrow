"""The best rows of the fused Q3 and Q10, and the customers that Q10 looks up for them."""

from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
import random
import struct
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

import metal_arrow as ma
from metal_arrow import _tpch_fused as tf
from metal_arrow.parquet import _plugin
from tpch_tables import SINGLE_PAGES

EPOCH = date(1970, 1, 1)
CUTOFF, START, END = ((date(1995, m, 1) - EPOCH).days for m in (3, 1, 4))
SHIPPED = CUTOFF + 10
NATIONS = ["ALGERIA", "BRAZIL", "CANADA"]
CUSTOMERS = 2600  # keys in several blocks of the table that the best rows are picked from


def _money(values):
    return pa.array([Decimal(v).scaleb(-2) for v in values], pa.decimal128(18, 2))


def _dates(days):
    return pa.array([EPOCH + timedelta(days=d) for d in days], pa.date32())


def _text(key, column, words=1):
    """Letters that do not compress, then short patterns that repeat a little or often."""
    rng = random.Random(f"{key} {column}")
    def letters(n):
        return "".join(rng.choices("abcdefghij klmnopqrstuvwxyz,.", k=n))
    pattern = letters(rng.randint(1, 20))
    return (letters(rng.randrange(60 * words)) + pattern * rng.choice((0, 1, 2, 3, 30))
            + pattern[:rng.randint(0, 20)] + column + str(key))


class TopRowsTests(unittest.TestCase):
    def setUp(self):
        ctx = ma.get_context()
        if not ctx.metal or not hasattr(_plugin(ctx.lib), "metal_arrow_tpch_q10"):
            self.skipTest("requires the Metal TPC-H fused routes")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.write("nation", n_nationkey=[0, 1, 2], n_name=NATIONS)

    def write(self, name, *, required=False, **options):
        columns = {k: options.pop(k) for k in list(options) if "_" in k and k[1:2] == "_"}
        table = pa.table(columns)
        if required:
            table = table.cast(pa.schema([f.with_nullable(False) for f in table.schema]))
        pq.write_table(table, self.root / f"{name}.parquet", store_decimal_as_integer=True,
                       **{"compression": "zstd", "use_dictionary": False, "row_group_size": 700,
                          "data_page_size": 1 << 24, "write_batch_size": 1 << 20, **SINGLE_PAGES, **options})

    def write_customers(self, keys, *, words=12, **options):
        self.customers = {
            k: (_text(k, "name"), (k * 37 % 2000 - 1000) * 100 + 7, NATIONS[k % 3], _text(k, "address"),
                _text(k, "phone"), _text(k, "comment", words)) for k in keys
        }
        names, balances, nations, addresses, phones, comments = zip(*(self.customers[k] for k in keys))
        self.write("customer", c_custkey=keys, c_name=names, c_address=addresses,
                   c_nationkey=[NATIONS.index(n) for n in nations], c_phone=phones, c_acctbal=_money(balances),
                   c_mktsegment=["BUILDING"] * len(keys), c_comment=comments, **options)

    def sell(self, items):
        """One order for each (customer, day, [(price, discount), ...]), with keys from 1 on."""
        orders = list(enumerate(items, 1))
        self.write("orders", o_orderkey=[k for k, _ in orders], o_custkey=[c for _, (c, _, _) in orders],
                   o_orderdate=_dates([d for _, (_, d, _) in orders]), o_shippriority=[k % 5 for k, _ in orders])
        lines = [(k, *line) for k, (_, _, sold) in orders for line in sold]
        self.write("lineitem", l_orderkey=[k for k, _, _ in lines], l_extendedprice=_money([p for _, p, _ in lines]),
                   l_discount=_money([d for _, _, d in lines]), l_returnflag=["R"] * len(lines),
                   l_shipdate=_dates([SHIPPED] * len(lines)))

    def best_orders(self, items):
        rows = [(k, sum(p * (100 - d) for p, d in lines), day, k % 5) for k, (_, day, lines) in enumerate(items, 1)]
        return sorted(rows, key=lambda r: (-r[1], r[2], r[0]))[:10]

    def best_customers(self, items):
        rows = [(c, sum(p * (100 - d) for p, d in lines)) for c, _, lines in items]
        return [(c, name, revenue, *rest) for c, revenue in sorted(rows, key=lambda r: (-r[1], r[0]))[:20]
                for name, *rest in [self.customers[c]]]

    def q03(self):
        return tf.try_tpch_q03(self.root, "BUILDING", CUTOFF)

    def q10(self):
        return tf.try_tpch_q10(self.root, START, END)

    def check(self, table, expected):
        self.assertIsNotNone(table, "unexpected fallback to the general plan")
        self.assertEqual(list(zip(*table.to_pydict().values())), expected)

    def check_winners(self, winners):
        """Sells the most to `winners` and compares Q10's result."""
        rng = random.Random(len(winners))
        # A third of the customers, because the plan's hash tables have 2048 slots.
        items = [(c, START, [((50_000 if c in winners else 100) + rng.randrange(1000), rng.randrange(5))])
                 for c in self.customers if c in winners or c % 3 == 0]
        self.sell(items)
        self.check(self.q10(), self.best_customers(items))

    def test_ties_in_different_blocks(self):
        self.write_customers(range(1, CUSTOMERS + 1))
        rng = random.Random(1)
        for prices, unit in ((1, 1), (2, 1), (40, 1), (10_000, 1), (40, 10**11), (10_000, 10**9 + 7)):
            with self.subTest(prices=prices, unit=unit):
                items = [(c, START + rng.randrange(4), [(rng.randrange(prices) * unit, 5)] * rng.randint(1, 3))
                         for c in range(1, CUSTOMERS + 1, 2)]
                self.sell(items)
                self.check(self.q03(), self.best_orders(items))
                self.check(self.q10(), self.best_customers(items))

    def test_fewer_rows_than_the_limit(self):
        self.write_customers(range(1, CUSTOMERS + 1))
        items = [(c, START, [(5, 0)]) for c in (CUSTOMERS, 600, 1)]
        self.sell(items)
        self.check(self.q03(), self.best_orders(items))
        self.check(self.q10(), self.best_customers(items))

    def test_sums_above_int64_are_reported(self):
        self.write_customers([1, 2])
        largest = (1 << 56) - 1
        rest = (1 << 64) - 1 - 2 * largest * 100
        # The first sum is just above the limit, the second the largest that 64 bits can hold.
        for lines in ([(largest, 0), (1 << 54, 0), (1 << 50, 0)] * 2, [(largest, 0)] * 2 + [(rest // 100, 0), (rest % 100, 99)]):
            total = sum(p * (100 - d) for p, d in lines)
            self.assertTrue(1 << 63 <= total < 1 << 64)
            self.sell([(1, START, [(100, 0)]), (2, START, lines)])
            for plan in (self.q03, self.q10):
                with self.subTest(total=total, plan=plan.__name__), self.assertRaisesRegex(Exception, "int64"):
                    plan()

    def test_customers_in_any_order(self):
        rng = random.Random(2)
        dense = list(range(1, CUSTOMERS + 1))
        layouts = {"sorted": dense, "with gaps": [k for k in range(1, 2 * CUSTOMERS) if k % 5 < 3][:CUSTOMERS]}
        # The keys of each row group still fill its range, but one group is not in order.
        layouts["one group reversed"] = dense[:700] + dense[700:1400][::-1] + dense[1400:]
        layouts["shuffled"] = rng.sample(dense, len(dense))
        for name, keys in layouts.items():
            with self.subTest(layout=name):
                self.write_customers(keys)
                self.check_winners(set(rng.sample(keys, 15)) | {keys[0], keys[699], keys[700], keys[-1]})

    def test_customers_without_a_single_match_decline(self):
        self.write_customers([*range(1, 1001), *range(1002, 1101)])
        items = [(c, START, [(100 + c, 0)]) for c in (5, 900, 1001)]
        self.sell(items[:2])
        self.check(self.q10(), self.best_customers(items[:2]))
        self.sell(items)
        self.assertIsNone(self.q10())
        cases = {
            "missing in a row group": ([*range(1, 1001), *range(1002, 1101)], 1001),
            "missing between row groups": ([*range(1, 701), *range(800, 900)], 750),
            "missing, another one twice": ([1, 2, 2, 4], 3),
            "twice in a row group": ([*range(1, 11), 5], 5),
            "twice in a full range": ([1, 2, 2, 4], 2),
            "in two row groups": ([*range(1, 1001), 600], 600),
        }
        for name, (keys, customer) in cases.items():
            with self.subTest(case=name):
                self.write_customers(keys)
                self.sell([(customer, START, [(100, 0)])])
                self.assertIsNone(self.q10())

    def test_second_customer_behind_the_best_declines(self):
        # With the revenue counted for both rows it might be one of the best.
        self.write_customers([*range(1, 31), 30])
        self.sell([(c, START, [(1000 - c, 0)]) for c in range(1, 31)])
        self.assertIsNone(self.q10())

    def test_customers_outside_their_statistics_decline(self):
        key, path = 1_234_567, self.root / "customer.parquet"
        self.write_customers([1, 2, key])
        items = [(c, START, [(c, 0)]) for c in (1, 2, key)]
        self.sell(items)
        self.check(self.q10(), self.best_customers(items))
        data = path.read_bytes()
        footer = len(data) - 8 - struct.unpack("<I", data[-8:-4])[0]
        head, tail = data[:footer], data[footer:]
        self.assertIn(struct.pack("<q", key), tail)
        path.write_bytes(head + tail.replace(struct.pack("<q", key), struct.pack("<q", 100)))
        self.assertIsNone(self.q10())

    def test_second_customer_with_one_key_declines_q03(self):
        self.write_customers([1, 2, 3, 2])
        self.sell([(1, START, [(500, 0)]), (2, START, [(400, 0)])])
        self.assertIsNone(self.q03())

    def test_priorities_outside_their_statistics_decline_q03(self):
        self.write_customers([1, 2, 3])
        self.sell([(1, START, [(500, 0)]), (2, START, [(400, 0)])])
        priority, path = 123456789, self.root / "orders.parquet"
        self.write("orders", o_orderkey=[1, 2], o_custkey=[1, 2], o_orderdate=_dates([START] * 2),
                   o_shippriority=pa.array([priority] * 2, pa.int32()))
        self.check(self.q03(), [(1, 50_000, START, priority), (2, 40_000, START, priority)])
        data = path.read_bytes()
        footer = len(data) - 8 - struct.unpack("<I", data[-8:-4])[0]
        head, tail = data[:footer], data[footer:]
        self.assertIn(struct.pack("<i", priority), tail)
        path.write_bytes(head + tail.replace(struct.pack("<i", priority), bytes(4)))
        self.assertIsNone(self.q03())

    def test_strings_of_every_page_kind(self):
        rng = random.Random(3)
        keys = list(range(1, CUSTOMERS + 1))
        for options in ({}, {"required": True}, {"compression_level": 1}, {"compression_level": 19},
                        {"compression": "none"}, {"compression": "none", "required": True},
                        {"use_dictionary": ["c_comment", "c_name"], "dictionary_pagesize_limit": 1 << 24}):
            for rows in (CUSTOMERS, 1000, 64):
                with self.subTest(options=options, rows=rows):
                    self.write_customers(keys, row_group_size=rows, **options)
                    self.check_winners(set(rng.sample(keys, 20)))
                    self.check_winners({1, 2, 3, rows})
                    self.check_winners(set(keys[-20:]))

    def test_missing_strings_decline(self):
        self.write_customers(range(1, 101))
        table = pq.read_table(self.root / "customer.parquet")
        phones = table["c_phone"].to_pylist()
        phones[70] = None
        table = table.set_column(table.schema.get_field_index("c_phone"), "c_phone", pa.array(phones))
        pq.write_table(table, self.root / "customer.parquet", compression="zstd", use_dictionary=False,
                       store_decimal_as_integer=True, **SINGLE_PAGES)
        self.sell([(5, START, [(100, 0)])])
        self.assertIsNone(self.q10())

    def comment_page(self):
        """The bytes of the customer table, and where the only page of c_comment starts and ends."""
        path = self.root / "customer.parquet"
        group = pq.read_metadata(path).row_group(0)
        chunk = next(c for c in map(group.column, range(group.num_columns)) if c.path_in_schema == "c_comment")
        return path, path.read_bytes(), chunk.data_page_offset, chunk.data_page_offset + chunk.total_compressed_size

    def test_every_string_of_a_table(self):
        keys = list(range(1, 1601))
        for level in (1, 3, 19):
            self.write_customers(keys, words=2, compression_level=level)
            for first in range(0, len(keys), 20):
                with self.subTest(level=level, first=first):
                    items = [(key, START, [(1000 - key // 20, 0)]) for key in keys[first:first + 20]]
                    self.sell(items)
                    self.check(self.q10(), self.best_customers(items))

    def test_strings_across_blocks(self):
        # Most of these strings start in one Zstd block and end in another.
        keys = list(range(1, 41))
        self.write_customers(keys, words=3000)
        for key in keys:
            with self.subTest(customer=key):
                items = [(key, START, [(100, 0)])]
                self.sell(items)
                self.check(self.q10(), self.best_customers(items))

    def test_pages_that_only_libzstd_reads(self):
        self.write_customers(range(1, CUSTOMERS + 1), row_group_size=CUSTOMERS, compression_level=1, required=True)
        path, whole, begin, end = self.comment_page()
        begin = whole.index(b"\x28\xb5\x2f\xfd", begin)
        size = sum(len(c[-1]) + 4 for c in self.customers.values())
        page = pa.Codec("zstd").decompress(whole[begin:end], size).to_pybytes()
        smaller = pa.Codec("zstd", 19).compress(page).to_pybytes()
        # A frame to be skipped fills the space in front.
        room = end - begin - len(smaller) - 8
        self.assertGreater(room, 0)
        path.write_bytes(whole[:begin] + struct.pack("<II", 0x184D2A50, room) + bytes(room) + smaller + whole[end:])
        self.check_winners({5, 1000, CUSTOMERS})


if __name__ == "__main__":
    unittest.main()
