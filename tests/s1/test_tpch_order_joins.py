"""Fused Q5, Q7, Q8 and Q9 on random tables, against the same joins written out in Python."""

from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
import random
import struct
import tempfile
import unittest

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import metal_arrow as ma
from metal_arrow import _tpch_fused as tf
from metal_arrow.parquet import _plugin
from test_tpch_fused_routes import _dec, _write

EPOCH = date(1970, 1, 1)
REGIONS = {0: "AFRICA", 1: "ASIA", 2: "EUROPE"}
NATIONS = {k: (f"NATION {k}", k % 3) for k in range(10)}
STEEL, TIN = "ECONOMY ANODIZED STEEL", "SMALL PLATED TIN"
# The keys fill whole words of the order table, and do not start at the first position of one.
FIRST_ORDER, ORDERS, LINES = 1003, 1500, 9000
LAST_CUSTOMER, SUPPLIERS, PARTS = 120, 40, 60


def _day(year, month=1, day=1):
    return (date(year, month, day) - EPOCH).days


def _date(day):
    return EPOCH + timedelta(days=day)


class OrderJoinTests(unittest.TestCase):
    def setUp(self):
        ctx = ma.get_context()
        if not ctx.metal or not hasattr(_plugin(ctx.lib), "metal_arrow_tpch_q09"):
            self.skipTest("requires the Metal TPC-H fused routes")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        rng = random.Random(5)
        self.suppliers = {k: rng.randrange(10) for k in range(1, SUPPLIERS + 1)}
        self.customers = {k: rng.randrange(10) for k in range(1, LAST_CUSTOMER + 1) if k % 7}
        self.parts = [(k, rng.choice(["dark green", "red"]), rng.choice([STEEL, TIN])) for k in range(1, PARTS + 1)]
        # One part has as many suppliers as the plan can take.
        self.costs = [((k, s), rng.randrange(1, 100_000)) for k, _, _ in self.parts
                      for s in rng.sample(range(1, SUPPLIERS + 1), 8 if k == 3 else rng.randint(1, 5))]
        # Some orders belong to customers that do not exist, below, between and above the known ones.
        self.orders = [(FIRST_ORDER + i, rng.randint(0, LAST_CUSTOMER + 20), _day(1990) + rng.randrange(15 * 365))
                       for i in range(ORDERS)]
        rng.shuffle(self.orders)
        # Some lines have no order, inside and outside the range of keys, or a pair that no supplier offers.
        self.unused_keys = [key for key, _, _ in self.orders[:50]]
        del self.orders[:50]
        pairs = [pair for pair, _ in self.costs]
        self.lines = [
            (rng.randint(FIRST_ORDER - 9, FIRST_ORDER + ORDERS + 9),
             *(rng.choice(pairs) if rng.random() < 0.9 else (rng.randint(1, PARTS + 5), rng.randint(1, SUPPLIERS + 5))),
             rng.randint(1, 50), rng.randrange(10_000_000), rng.randint(0, 99), _day(1994) + rng.randrange(1500))
            for _ in range(LINES)
        ]
        self.write_all()

    def write_all(self):
        def write(name, rows, **columns):
            _write(self.root / f"{name}.parquet", pa.table({
                k: make([row[i] for row in rows]) for i, (k, make) in enumerate(columns.items())
            }), row_group_size=700, use_dictionary=False)
        def money(values):
            return pa.array([v / 100 for v in values]).cast(pa.decimal128(15, 2))
        def days(values):
            return pa.array([_date(v) for v in values], pa.date32())
        def ints(values):
            return pa.array(values, pa.int64())
        write("region", list(REGIONS.items()), r_regionkey=ints, r_name=pa.array)
        write("nation", [(k, *v) for k, v in NATIONS.items()], n_nationkey=ints, n_name=pa.array, n_regionkey=ints)
        write("supplier", list(self.suppliers.items()), s_suppkey=ints, s_nationkey=ints)
        write("customer", list(self.customers.items()), c_custkey=ints, c_nationkey=ints)
        write("part", self.parts, p_partkey=ints, p_name=pa.array, p_type=pa.array)
        write("partsupp", [(*pair, cost) for pair, cost in self.costs],
              ps_partkey=ints, ps_suppkey=ints, ps_supplycost=money)
        write("orders", self.orders, o_orderkey=ints, o_custkey=ints, o_orderdate=days)
        write("lineitem", self.lines, l_orderkey=ints, l_partkey=ints, l_suppkey=ints,
              l_quantity=lambda q: money([100 * v for v in q]), l_extendedprice=money, l_discount=money,
              l_shipdate=days)

    def joined(self):
        """Lines with their order's day and the nations of the customer and the supplier, or None."""
        orders = {key: (day, self.customers.get(customer)) for key, customer, day in self.orders}
        for key, part, supplier, quantity, price, discount, ship in self.lines:
            if key in orders and supplier in self.suppliers:
                day, customer_nation = orders[key]
                yield (day, customer_nation, self.suppliers[supplier], part, supplier, quantity,
                       price * (100 - discount), ship)

    def q05(self):
        return tf.try_tpch_q05(self.root, "ASIA", _day(1994), _day(1997))

    def q07(self, first="NATION 2", second="NATION 7"):
        return tf.try_tpch_q07(self.root, first, second, _day(1995), _day(1996), _day(1997), 1995, 1996)

    def q08(self):
        return tf.try_tpch_q08(self.root, "ASIA", "NATION 5", STEEL, _day(1995), _day(1996), _day(1997), 1995, 1996)

    def q09(self):
        return tf.try_tpch_q09(self.root, "green")

    def rows(self, table):
        self.assertIsNotNone(table, "unexpected fallback to the general plan")
        return list(zip(*table.to_pydict().values()))

    def test_q05(self):
        revenue = defaultdict(int)
        for day, customer, supplier, _, _, _, amount, _ in self.joined():
            if _day(1994) <= day < _day(1997) and customer == supplier and NATIONS[supplier][1] == 1:
                revenue[NATIONS[supplier][0]] += amount
        self.assertEqual(len(revenue), 3)
        self.assertEqual(self.rows(self.q05()), sorted(revenue.items(), key=lambda kv: -kv[1]))

    def test_q07(self):
        revenue = defaultdict(int)
        for _, customer, supplier, _, _, _, amount, ship in self.joined():
            if {customer, supplier} == {2, 7} and _day(1995) <= ship < _day(1997):
                revenue[NATIONS[supplier][0], NATIONS[customer][0], _date(ship).year] += amount
        self.assertEqual(len(revenue), 4)
        self.assertEqual(self.rows(self.q07()), [(*key, revenue[key]) for key in sorted(revenue)])

    def test_q07_with_one_nation_twice_declines(self):
        # SQL adds up the trade within the nation, which the plan always leaves out.
        self.assertIsNone(self.q07("NATION 2", "NATION 2"))

    def check_q08(self, wanted):
        total, target = defaultdict(int), defaultdict(int)
        steel = {key for key, _, kind in self.parts if kind == STEEL}
        for day, customer, supplier, part, _, _, amount, _ in self.joined():
            year = _date(day).year
            if part in steel and customer is not None and NATIONS[customer][1] == 1 and year in (1995, 1996):
                total[year] += amount
                target[year] += amount * (supplier in wanted)
        rows = self.rows(self.q08())
        self.assertEqual([year for year, _ in rows], [1995, 1996])
        for year, share in rows:
            self.assertGreater(target[year], 0)
            self.assertAlmostEqual(share, target[year] / total[year], places=12)

    def test_q08(self):
        self.check_q08({5})

    def test_q08_with_two_nations_of_the_wanted_name(self):
        _write(self.root / "nation.parquet", pa.table({
            "n_nationkey": pa.array(list(NATIONS), pa.int64()),
            "n_name": [name if key != 4 else "NATION 5" for key, (name, _) in NATIONS.items()],
            "n_regionkey": pa.array([region for _, region in NATIONS.values()], pa.int64()),
        }))
        self.check_q08({4, 5})

    def test_q09(self):
        profit = defaultdict(int)
        green = {key for key, name, _ in self.parts if "green" in name}
        costs = dict(self.costs)
        for day, _, supplier, part, key, quantity, amount, _ in self.joined():
            if part in green and (part, key) in costs:
                profit[NATIONS[supplier][0], _date(day).year] += amount - costs[part, key] * quantity * 100
        self.assertEqual({year for _, year in profit}, set(range(1990, 2005)))
        self.assertLess(min(profit.values()), 0)
        self.assertGreater(max(profit.values()), 0)
        expected = sorted(profit.items(), key=lambda kv: (kv[0][0], -kv[0][1]))
        self.assertEqual(self.rows(self.q09()), [(*key, value) for key, value in expected])

    def test_wanted_lines_without_revenue_decline(self):
        # The plans take a sum of zero for a group without rows, but such a group belongs to the result.
        self.lines = [(*line[:4], 0, *line[5:]) for line in self.lines]
        self.write_all()
        for plan in (self.q05, self.q07, self.q08):
            with self.subTest(plan=plan.__name__):
                self.assertIsNone(plan())
        self.assertIsNotNone(self.q09())

    def test_nations_with_one_name(self):
        # The result has one row per name, which the plans can only build from one nation.
        names = [name if key != 4 else "NATION 7" for key, (name, _) in NATIONS.items()]
        _write(self.root / "nation.parquet", pa.table({
            "n_nationkey": pa.array(list(NATIONS), pa.int64()), "n_name": names,
            "n_regionkey": pa.array([region for _, region in NATIONS.values()], pa.int64()),
        }))
        self.assertIsNone(self.q05())
        self.assertIsNone(self.q09())
        revenue = defaultdict(int)
        for _, customer, supplier, _, _, _, amount, ship in self.joined():
            if (customer == 2 and supplier in (4, 7) or customer in (4, 7) and supplier == 2) and _day(1995) <= ship < _day(1997):
                revenue[names[supplier], names[customer], _date(ship).year] += amount
        self.assertEqual(self.rows(self.q07()), [(*key, revenue[key]) for key in sorted(revenue)])

    def test_second_order_with_one_key_declines(self):
        customer = next(k for k, nation in self.customers.items() if NATIONS[nation][1] == 1)
        partner = next(k for k, nation in self.customers.items() if nation == 7)
        plans = (("q05", customer, _day(1995)), ("q07", partner, _day(1995)), ("q08", customer, _day(1995)),
                 ("q09", 1, _day(2004)))
        orders = self.orders
        for plan, buyer, day in plans:
            with self.subTest(plan=plan):
                self.orders = [*orders, *[(self.unused_keys[0], buyer, day)] * 2]
                self.write_all()
                self.assertIsNone(getattr(self, plan)())

    def test_second_order_that_does_not_qualify_is_ignored(self):
        customer = next(k for k, nation in self.customers.items() if NATIONS[nation][1] == 1)
        key = self.unused_keys[0]
        orders = self.orders
        for plan in ("q05", "q08"):
            with self.subTest(plan=plan):
                self.orders = [*orders, (key, customer, _day(1995))]
                self.write_all()
                expected = self.rows(getattr(self, plan)())
                self.orders = [*self.orders, (key, customer, _day(2001)), (key, 0, _day(1995))]
                self.write_all()
                self.assertEqual(self.rows(getattr(self, plan)()), expected)

    def test_orders_outside_their_statistics_decline(self):
        path = self.root / "orders.parquet"
        meta = pq.read_metadata(path)
        data = path.read_bytes()
        footer = len(data) - 8 - struct.unpack("<I", data[-8:-4])[0]
        head, tail = data[:footer], data[footer:]
        for group in range(meta.num_row_groups):
            last = struct.pack("<q", meta.row_group(group).column(0).statistics.max)
            self.assertIn(last, tail)
            tail = tail.replace(last, struct.pack("<q", FIRST_ORDER + 100))
        path.write_bytes(head + tail)
        for plan in (self.q05, self.q07, self.q08, self.q09):
            with self.subTest(plan=plan.__name__):
                self.assertIsNone(plan())

    def test_decimal_keys_with_a_fraction_decline(self):
        # The stored integers of such a column are a multiple of the keys.
        for table, name in (("orders", "o_orderkey"), ("orders", "o_custkey"), ("supplier", "s_nationkey")):
            with self.subTest(column=name):
                self.write_all()
                path = self.root / f"{table}.parquet"
                rows = pq.read_table(path)
                keys = _dec(rows[name].to_pylist())
                _write(path, rows.set_column(rows.schema.get_field_index(name), name, keys), use_dictionary=False)
                for plan in (self.q05, self.q07, self.q08):
                    self.assertIsNone(plan())

    def test_q09_declines_what_its_tables_cannot_hold(self):
        green = next(p for p in self.parts if "green" in p[1])
        keys, costs = {o[0] for o in self.orders}, dict(self.costs)
        sold = next(pair for key, *pair in (line[:3] for line in self.lines)
                    if key in keys and pair[0] == green[0] and tuple(pair) in costs)
        cases = {
            "part twice": lambda: self.parts.append(green),
            "supplier twice for a part": lambda: self.costs.append((tuple(sold), 5)),
            "year before the table": lambda: self.orders.append((self.unused_keys[0], 1, _day(1989, 12, 31))),
            "year after the table": lambda: self.orders.append((self.unused_keys[0], 1, _day(2005))),
        }
        saved = {name: list(getattr(self, name)) for name in ("parts", "costs", "orders")}
        for name, damage in cases.items():
            with self.subTest(case=name):
                for field, rows in saved.items():
                    setattr(self, field, list(rows))
                damage()
                self.write_all()
                self.assertIsNone(self.q09())

    def test_second_row_with_one_key_declines(self):
        # Each line would count once for both rows.
        asian, partner = lambda nation: NATIONS[nation][1] == 1, lambda nation: nation in (2, 7)
        def find(rows, wanted):
            return next(key for key, value in rows if wanted(value))
        suppliers, customers = self.suppliers.items(), self.customers.items()
        steel = [(key, kind) for key, _, kind in self.parts]
        cases = [("q05", "supplier", find(suppliers, asian)), ("q05", "customer", find(customers, asian)),
                 ("q07", "supplier", find(suppliers, partner)), ("q07", "customer", find(customers, partner)),
                 ("q08", "supplier", 7), ("q08", "customer", find(customers, asian)),
                 ("q08", "part", find(steel, STEEL.__eq__)), ("q09", "supplier", 7)]
        for plan, table, key in cases:
            with self.subTest(plan=plan, table=table):
                self.write_all()
                path = self.root / f"{table}.parquet"
                rows = pq.read_table(path)
                self.assertIsNotNone(getattr(self, plan)())
                _write(path, pa.concat_tables([rows, rows.filter(pc.equal(rows.column(0), key))]))
                self.assertEqual(pq.read_metadata(path).num_rows, len(rows) + 1)
                self.assertIsNone(getattr(self, plan)())

    def test_wanted_region_twice_declines(self):
        # Every row of the join would count twice.
        _write(self.root / "region.parquet", pa.table({
            "r_regionkey": pa.array([0, 1, 2, 1], pa.int64()), "r_name": ["AFRICA", "ASIA", "EUROPE", "ASIA"],
        }))
        self.assertIsNone(self.q05())


if __name__ == "__main__":
    unittest.main()
