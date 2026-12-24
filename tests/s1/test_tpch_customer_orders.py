"""Fused Q4, Q6, Q12, Q13, Q18, Q21 and Q22 on random tables, against the same queries written out in Python."""

from collections import Counter, defaultdict
import copy
import itertools
from pathlib import Path
import random
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

import metal_arrow as ma
from metal_arrow import _tpch_fused as tf
from metal_arrow.parquet import _plugin
from tpch_tables import (FEW_VALUES, TABLES, Customer, Line, Nation, Order, Supplier, table, without_index_bits,
                         write_table)

PRIORITIES = ["1-URGENT", "2-HIGH", "3-MEDIUM", "4-NOT SPECIFIED", "5-LOW"]
MODES = ["AIR", "MAIL", "RAIL", "REG AIR", "SHIP"]
CODES = ["13", "17", "18", "23", "29", "30", "31"]
START, END = 9000, 9100


def q04(t, start=START, end=END):
    late = {line.order for line in t.lineitem if line.committed < line.received}
    return sorted(Counter(o.priority for o in t.orders if start <= o.day < end and o.key in late).items())


def q06(t, start=START, end=END):
    amounts = [line.price * line.discount for line in t.lineitem
               if start <= line.shipped < end and 5 <= line.discount <= 7 and line.quantity < 2400]
    return [(sum(amounts) if amounts else None,)]


def grouped(rows, key, value):
    """The values of all rows with the same key, as a dictionary of lists. Keys may occur several times."""
    out = defaultdict(list)
    for row in rows:
        out[key(row)].append(value(row))
    return out


def q12(t, start=START, end=END):
    priorities = grouped(t.orders, lambda o: o.key, lambda o: o.priority)
    counts = Counter((line.mode, priority in PRIORITIES[:2]) for line in t.lineitem
                     if line.mode in ("MAIL", "SHIP") and line.shipped < line.committed < line.received
                     and start <= line.received < end for priority in priorities[line.order])
    return [(mode, counts[mode, True], counts[mode, False]) for mode in ("MAIL", "SHIP")
            if counts[mode, True] or counts[mode, False]]


def q13(t, first="special", second="requests"):
    def excluded(text):
        at = text.find(first)
        return at >= 0 and text.find(second, at + len(first)) >= 0
    orders = Counter(o.customer for o in t.orders if not excluded(o.comment))
    return sorted(Counter(orders[c.key] for c in t.customer).items(), key=lambda row: (-row[1], -row[0]))


def q18(t, most=300):
    quantity, sums = Counter(), Counter()
    for line in t.lineitem:
        quantity[line.order] += line.quantity
    names = grouped(t.customer, lambda c: c.key, lambda c: c.name)
    for o in t.orders:
        if quantity[o.key] > 100 * most:
            for name in names[o.customer]:
                sums[name, o.customer, o.key, o.day, o.price] += quantity[o.key]
    return sorted(((*key, total) for key, total in sums.items()), key=lambda row: (-row[4], row[3], row[2]))[:100]


def q21(t, nation="SAUDI ARABIA"):
    nations = Counter(n.key for n in t.nation if n.name == nation)
    names = grouped(t.supplier, lambda s: s.key, lambda s: (s.name, nations[s.nation]))
    failed = Counter(o.key for o in t.orders if o.status == "F")
    suppliers, late = defaultdict(set), defaultdict(set)
    for line in t.lineitem:
        suppliers[line.order].add(line.supplier)
        if line.received > line.committed:
            late[line.order].add(line.supplier)
    waits = Counter()
    for line in t.lineitem:
        if line.received > line.committed and len(suppliers[line.order]) > 1 and len(late[line.order]) == 1:
            for name, times in names[line.supplier]:
                waits[name] += failed[line.order] * times
    return sorted(((name, n) for name, n in waits.items() if n), key=lambda row: (-row[1], row[0]))[:100]


def q22(t):
    known = [c for c in t.customer if c.phone[:2] in CODES]
    positive = [c.balance for c in known if c.balance > 0]
    total = sum(positive)
    buyers = {o.customer for o in t.orders}
    groups = defaultdict(list)
    for c in known:
        if c.balance * len(positive) > total and c.key not in buyers:
            groups[c.phone[:2]].append(c.balance)
    return [(code, len(groups[code]), sum(groups[code])) for code in sorted(groups)]


PLANS = {
    q04: lambda root, start=START, end=END: tf.try_tpch_q04(root, start, end, PRIORITIES),
    q06: lambda root, start=START, end=END: tf.try_tpch_q06(root, start, end, 5, 7, 24),
    q12: lambda root, start=START, end=END: tf.try_tpch_q12(root, "SHIP", "MAIL", start, end),
    q13: lambda root, *words: tf.try_tpch_q13(root, *words or ("special", "requests")),
    q18: lambda root, most=300: tf.try_tpch_q18(root, most),
    q21: lambda root, nation="SAUDI ARABIA": tf.try_tpch_q21(root, nation),
    q22: lambda root: tf.try_tpch_q22(root, CODES),
}


class Tables:
    """The tables as lists of rows, and how each is stored."""

    def __init__(self):
        self.orders, self.lineitem, self.customer, self.supplier = [], [], [], []
        self.nation = [Nation(k, name, k % 5) for k, name in enumerate(("ALGERIA", "SAUDI ARABIA", "VIETNAM"))]
        self.sizes, self.options = {}, {"required": False}

    def changed(self, **tables):
        """The same tables except for these."""
        out = copy.copy(self)
        out.__dict__.update(tables)
        return out

    def write(self, root):
        options = dict(self.options)
        required = options.pop("required")
        for name in TABLES:
            write_table(Path(root) / f"{name}.parquet", table(name, getattr(self, name), required),
                        self.sizes.get(name), **options)


def comment(rng):
    """Few words, so that both of Q13's often occur: in order or not, overlapping, or almost."""
    words = ["special", "requests", "specia", "l", "equests", "specialrequests", "requestspecial", "é", "",
             "carefully"]
    return rng.choice(["", " "]).join(rng.choices(words, k=rng.randrange(6)))


def random_tables(rng, orders=1500, customers=150, suppliers=40, first_key=1, step=8):
    """Orders with keys that have gaps. A few orders have no lines, one line, or very many. Some customers have no
    orders, and some orders no customer, unless they are large enough for Q18. Most lines are a few days late or not."""
    t = Tables()
    t.customer = [Customer(k, f"Customer#{k:09}" if k % 7 else "Åse " * (k // 7), f"{rng.randint(10, 34)}-{k:07}",
                           rng.randint(-99999, 999999)) for k in range(1, customers + 1) if k % 11]
    t.supplier = [Supplier(k, f"Supplier#{k * 7919 % 10007:09}", rng.randrange(3)) for k in range(1, suppliers + 1)]
    key = first_key
    for _ in range(orders):
        size = rng.choice([0, 1, 1, 2, 3, 4, 5, 6, 7, 7]) if rng.random() < 0.99 else rng.randint(100, 900)
        some_suppliers = [rng.randint(1, suppliers) for _ in range(3)]
        tardy = rng.choice([0.2, 0.7])
        quantity = 0
        for _ in range(size):
            committed = rng.randint(START - 50, END + 50)
            received = committed + (rng.randint(1, 9) if rng.random() < tardy else -rng.randrange(9))
            t.lineitem.append(Line(key, rng.choice(some_suppliers), 100 * rng.randint(1, 50), rng.randrange(10**7),
                                   rng.randint(0, 10), committed + rng.randint(-20, 2), committed, received,
                                   rng.choice(MODES)))
            quantity += t.lineitem[-1].quantity
        buyer = rng.choice(t.customer).key if quantity > 30000 else rng.randint(1, customers + 5)
        t.orders.append(Order(key, buyer, rng.choice("FFO"), rng.randrange(10**7), rng.randint(START - 150, END + 50),
                              rng.choice(PRIORITIES), comment(rng)))
        key += rng.randint(1, step)
    rng.shuffle(t.customer)
    rng.shuffle(t.supplier)
    return t


def split(rng, rows):
    """Sizes of row groups for so many rows: some have none, some one, and some almost all."""
    sizes, usual = [], rng.choice([7, 100, 1000, 5000])
    while rows:
        size = min(rows, rng.choice([0, 1, rng.randint(1, usual), usual, rng.randint(1, rows)]))
        sizes.append(size)
        rows -= size
    return sizes + [0] * rng.randrange(2)


def small_tables(seed=1, **options):
    return random_tables(random.Random(seed), **{"orders": 300, "customers": 60, "suppliers": 12, **options})


# The columns that each plan reads.
READS = {
    q04: "o_orderkey o_orderdate o_orderpriority l_orderkey l_commitdate l_receiptdate",
    q06: "l_shipdate l_discount l_quantity l_extendedprice",
    q12: "o_orderkey o_orderpriority l_orderkey l_shipmode l_shipdate l_commitdate l_receiptdate",
    q13: "c_custkey o_custkey o_comment",
    q18: "c_custkey c_name o_orderkey o_custkey o_orderdate o_totalprice l_orderkey l_quantity",
    q21: "s_suppkey s_nationkey s_name o_orderkey o_orderstatus l_orderkey l_suppkey l_commitdate l_receiptdate "
         "n_nationkey n_name",
    q22: "c_custkey c_phone c_acctbal o_custkey",
}


class CustomerOrderTests(unittest.TestCase):
    def setUp(self):
        ctx = ma.get_context()
        if not ctx.metal or not hasattr(_plugin(ctx.lib), "metal_arrow_tpch_q22"):
            self.skipTest("requires the Metal TPC-H fused routes")
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def rows(self, query, *arguments):
        """What the plan answers, or None if it declines."""
        got = PLANS[query](self.root, *arguments)
        return None if got is None else list(zip(*got.to_pydict().values()))

    def check(self, tables, query, *arguments, may_decline=False):
        """The plan gives the same rows in the same order as the reference."""
        got, expected = self.rows(query, *arguments), query(tables, *arguments)
        if got is None and may_decline:
            return None
        self.assertIsNotNone(got, f"{query.__name__} declines")
        self.assertEqual(got, expected)
        return expected

    def check_after_writing(self, tables, query, *arguments, **options):
        tables.write(self.root)
        return self.check(tables, query, *arguments, **options)

    def check_all(self, tables, **options):
        for query in PLANS:
            with self.subTest(plan=query.__name__):
                self.check(tables, query, **options)

    def test_random_tables(self):
        for seed in range(12):
            rng = random.Random(seed)
            t = random_tables(rng, orders=rng.choice([1, 40, 1500]), first_key=rng.choice([1, 1003, 2**32 - 20000]))
            if seed % 3 == 0:
                rng.shuffle(t.orders)
            for name in TABLES:
                t.sizes[name] = split(rng, len(getattr(t, name)))
            t.options = {"required": rng.random() < 0.3,
                         "dictionary": lambda group, r=rng: r.choice([True, False, FEW_VALUES]),
                         "codec": lambda group, r=rng: r.choice(["zstd", "zstd", "none"])}
            t.write(self.root)
            with self.subTest(seed=seed):
                self.check_all(t)

    def test_tables_without_rows(self):
        for name in TABLES:
            for sizes in ([], [0], [0, 0]):
                with self.subTest(table=name, sizes=sizes):
                    t = small_tables(orders=20)
                    getattr(t, name).clear()
                    t.sizes[name] = sizes
                    t.write(self.root)
                    self.check_all(t)

    def test_tables_with_one_row(self):
        t = Tables()
        t.nation = [Nation(24, "SAUDI ARABIA", 4)]
        t.supplier = [Supplier(7, "Supplier#7", 24)]
        t.customer = [Customer(3, "Customer#3", "13-3", 100)]
        t.orders = [Order(5, 3, "F", -250, START, "1-URGENT", "special requests")]
        t.lineitem = [Line(5, 7, 100, 1000, 5, START, START + 1, START + 2, "MAIL")]
        t.write(self.root)
        self.check_all(t)
        self.assertEqual(self.check(t, q18, 0), [("Customer#3", 3, 5, START, -250, 100)])
        self.assertEqual(self.check(t, q18, 1), [])

    def test_row_groups_without_qualifying_rows(self):
        # Only the third of five row groups has dates in the wanted range, in all columns or in one.
        for column in ("day", "received", "shipped", None):
            t = small_tables(orders=1000)
            for i, order in enumerate(t.orders):
                if i // 200 != 2 and column in ("day", None):
                    t.orders[i] = order._replace(day=END + i)
            group = len(t.lineitem) // 5 + 1
            for i, line in enumerate(t.lineitem):
                if i // group != 2 and column != "day":
                    t.lineitem[i] = line._replace(**{column or "received": START - 1 - i % 9})
            t.sizes = {"orders": [200] * 5, "lineitem": [group] * 4 + [len(t.lineitem) - 4 * group]}
            t.write(self.root)
            with self.subTest(column=column):
                self.check_all(t)

    def test_long_orders(self):
        # Orders with this many lines are the longest that always fit in the kernels of Q18 and Q21, which look at
        # 16 rows per thread and 4,096 per threadgroup. They start at all places of a thread's rows.
        t, rng = small_tables(orders=60), random.Random(2)
        lines = t.lineitem[:]
        t.lineitem = []
        for i, order in enumerate(t.orders):
            size = 4098 if i % 3 == 0 else rng.randint(1, 300) if i % 3 == 1 else 1
            t.lineitem += [line._replace(order=order.key, supplier=1 + (i + k // (size - 1 or 1)) % 12)
                           for k, line in enumerate(rng.choices(lines, k=size))]
            t.orders[i] = order._replace(status="F", customer=t.customer[i % len(t.customer)].key)
        # In half of the orders only the last line is late.
        last = {line.order: i for i, line in enumerate(t.lineitem)}
        for i, line in enumerate(t.lineitem):
            if line.order % 2:
                t.lineitem[i] = line._replace(received=line.committed + (last[line.order] == i))
        rows = len(t.lineitem)
        t.sizes["lineitem"] = [1, 4095, 4097, 8191, rows - 16384]
        t.write(self.root)
        self.assertGreater(len(self.check(t, q18)), 20)
        self.assertGreater(len(self.check(t, q21)), 1)
        for query in (q04, q12):
            self.check(t, query)
        # A longer one is too long for some threads.
        t.lineitem += [t.lineitem[-1]] * 5000
        t.sizes["lineitem"][-1] += 5000
        t.write(self.root)
        for query in (q18, q21):
            self.check(t, query, may_decline=True)

    def test_unsorted_lines(self):
        t = small_tables()
        rng = random.Random(3)
        rng.shuffle(t.lineitem)
        t.write(self.root)
        for query in PLANS:
            with self.subTest(plan=query.__name__):
                self.check(t, query, may_decline=query in (q18, q21))
        # Two neighbouring lines of different orders change places, at the start, at the end, and where one thread's
        # rows end and the next one's begin.
        t = small_tables()
        lines = t.lineitem[:]
        changes = [i for i in range(1, len(lines)) if lines[i - 1].order != lines[i].order]
        for i in (changes[0], changes[-1], next(i for i in changes if i % 16 == 0)):
            t.lineitem = [*lines[:i - 1], lines[i], lines[i - 1], *lines[i + 1:]]
            t.write(self.root)
            for query in (q18, q21):
                with self.subTest(row=i, plan=query.__name__):
                    self.check(t, query, may_decline=True)

    def test_lines_without_orders(self):
        t = small_tables(first_key=5000)
        rng = random.Random(4)
        keys = [o.key for o in t.orders]
        first, last = keys[0], keys[-1]
        big = [line for line in t.lineitem if line.order == keys[50]] * 9
        # Large orders that are not in the table: before, between and behind the known ones. The last one's key has the
        # same lower 32 bits as that of a known order.
        missing = {"before": 17, "between": next(k for k in range(first, last) if k not in keys), "behind": last + 1,
                   "zero": 0, "negative": keys[50] - 2**32, "far behind": keys[50] + 2**32}
        for place, key in missing.items():
            for size in (1, 1000):
                extra = [rng.choice(t.lineitem)._replace(order=key) for _ in range(size)]
                changed = t.changed(lineitem=sorted(t.lineitem + extra + big, key=lambda line: line.order))
                changed.write(self.root)
                for query in PLANS:
                    with self.subTest(place=place, size=size, plan=query.__name__):
                        self.check(changed, query,
                                   may_decline=place not in ("before", "between") and query in (q18, q21))

    def test_keys_below_one(self):
        # All keys of one kind are lower, so that the first one is zero or negative. Plans may decline them.
        t = small_tables()
        t.lineitem[:0] = [t.lineitem[0]] * 100  # the order with the first key is one that Q18 lists
        for less in (1, 30):
            for kind, plans, tables in (
                ("order", (q04, q12, q18, q21), {"orders": [o._replace(key=o.key - less) for o in t.orders],
                                                 "lineitem": [x._replace(order=x.order - less) for x in t.lineitem]}),
                ("customer", (q13, q18, q22), {"orders": [o._replace(customer=o.customer - less) for o in t.orders],
                                               "customer": [c._replace(key=c.key - less) for c in t.customer]}),
                ("supplier", (q21,), {"lineitem": [x._replace(supplier=x.supplier - less) for x in t.lineitem],
                                      "supplier": [s._replace(key=s.key - less) for s in t.supplier]}),
            ):
                changed = t.changed(**tables)
                changed.write(self.root)
                for query in PLANS:
                    with self.subTest(kind=kind, less=less, plan=query.__name__):
                        self.check(changed, query, may_decline=query in plans)

    def test_orders_with_one_key(self):
        t = small_tables(orders=400)
        orders, lines = t.orders, Counter(line.order for line in t.lineitem)
        # An order that Q18 lists, and one with a supplier that Q21 counts.
        listed = next(o for o in orders if lines[o.key] >= 100)
        counted = next(o for o in orders if q21(t.changed(orders=[o])))
        for first in (listed, counted):
            for change in ({}, {"status": "O"}, {"priority": "2-HIGH", "day": START}, {"priority": "5-LOW"},
                           {"customer": t.customer[0].key}):
                for at in (orders.index(first) + 1, len(orders)):
                    changed = t.changed(orders=[*orders[:at], first._replace(**change), *orders[at:]])
                    changed.write(self.root)
                    for query in PLANS:
                        with self.subTest(plan=query.__name__, lines=lines[first.key], change=change, at=at):
                            self.check(changed, query, may_decline=query in (q12, q18, q21))

    def test_suppliers_with_one_key(self):
        t = small_tables()
        name, _ = self.check_after_writing(t, q21)[0]
        supplier = next(s for s in t.supplier if s.name == name)
        for second in (supplier, supplier._replace(name="Another"), supplier._replace(nation=0)):
            for suppliers in ([second, *t.supplier], [*t.supplier, second]):
                with self.subTest(second=second, last=suppliers[-1] is second):
                    self.check_after_writing(t.changed(supplier=suppliers), q21, may_decline=second.nation == 1)

    def test_suppliers_with_one_name(self):
        # The result has a row for each name. The second supplier has orders that count, or has none, or is of another
        # nation, so that its orders do not count.
        t = small_tables()
        first, second = (name for name, _ in self.check_after_writing(t, q21)[:2])
        other = next(s.name for s in t.supplier if s.nation != 1)
        for renamed, decline in (([second], True), ([], True), ([other], False)):
            suppliers = [s._replace(name=first) if s.name in renamed else s for s in t.supplier]
            if not renamed:
                suppliers.append(Supplier(99, first, 1))
            with self.subTest(renamed=renamed):
                self.check_after_writing(t.changed(supplier=suppliers), q21, may_decline=decline)

    def test_nations_of_one_name(self):
        # One nation has the wanted name, or two have it, or it has a negative key.
        t = small_tables(suppliers=30)
        for nations, decline in (([Nation(1, "SAUDI ARABIA", 4), Nation(1, "VIETNAM", 2)], False),
                                 ([Nation(1, "SAUDI ARABIA", 4), Nation(2, "SAUDI ARABIA", 2)], True),
                                 ([Nation(1, "SAUDI ARABIA", 4), Nation(1, "SAUDI ARABIA", 4)], True),
                                 ([Nation(-7, "SAUDI ARABIA", 4), Nation(2, "VIETNAM", 2)], True)):
            suppliers = [s._replace(nation=-7) if nations[0].key < 0 and s.nation == 1 else s for s in t.supplier]
            with self.subTest(nations=nations):
                self.assertTrue(q21(t.changed(nation=nations, supplier=suppliers)))
                self.check_after_writing(t.changed(nation=nations, supplier=suppliers), q21, may_decline=decline)

    def test_null_values_decline(self):
        t = small_tables(orders=50)
        t.lineitem[:0] = [t.lineitem[0]] * 100  # an order for Q18, which reads the dates of such orders only
        self.assertEqual(len(self.check_after_writing(t, q18)), 1)
        columns = {name: table(name, getattr(t, name)) for name in TABLES}
        for name, whole in columns.items():
            t.write(self.root)
            for at, column in enumerate(whole.column_names):
                for few_values, version in itertools.product((True, False), ("1.0", "2.0")):
                    for row in (0, len(whole) - 1):
                        values = whole.column(at).combine_chunks()
                        holed = pa.concat_arrays([values[:row], pa.nulls(1, values.type), values[row + 1:]])
                        write_table(self.root / f"{name}.parquet", whole.set_column(at, whole.field(at), holed),
                                    dictionary=few_values, data_page_version=version)
                        for query, reads in READS.items():
                            with self.subTest(column=column, row=row, dictionary=few_values, version=version,
                                              plan=query.__name__):
                                # count(o_orderkey) in Q13 leaves out orders without a key.
                                if column in reads.split() or (query, column) == (q13, "o_orderkey"):
                                    self.assertIsNone(self.rows(query))
                                else:
                                    self.check(t, query)

    def test_page_layouts(self):
        t = small_tables(orders=1000)
        everything = set(PLANS)
        small_pages = {"data_page_size": 1000, "write_batch_size": 50}
        for must_answer, options in (
            (everything, {"codec": "none"}),
            (everything, {"version": "1.0"}),
            (everything, {"compression_level": 19}),
            (everything, {"write_page_index": True, "write_page_checksum": True}),
            (everything, {"store_decimal_as_integer": False}),
            (everything, {"codec": "snappy"}),
            (everything, {"data_page_version": "2.0"}),
            (everything, {"data_page_version": "2.0", "codec": "none"}),
            (everything, small_pages),
            (everything, {**small_pages, "dictionary": False, "codec": "none"}),
            (everything, {**small_pages, "data_page_version": "2.0", "codec": "snappy", "store_decimal_as_integer": False}),
            (everything, {"dictionary": True, "dictionary_pagesize_limit": 1000, "write_batch_size": 500}),
            ({q06}, {"write_statistics": False}),
            (set(), {"codec": "gzip"}),
            (set(), {"codec": "lz4"}),
            (set(), {"dictionary": False, "column_encoding": {"o_custkey": "DELTA_BINARY_PACKED",
                                                               "l_orderkey": "DELTA_BINARY_PACKED",
                                                               "l_shipdate": "BYTE_STREAM_SPLIT"}}),
        ):
            t.options = {"required": False, **options}
            t.write(self.root)
            for query in PLANS:
                with self.subTest(plan=query.__name__, **options):
                    self.check(t, query, may_decline=query not in must_answer)

    def test_dictionaries_of_one_value(self):
        # The first row group of some tables, and the third one of the lines, have a single value in most columns. Its
        # index takes one bit, or none, as some writers store it.
        t = small_tables(orders=900)
        for begin, values in ((0, {"quantity": 5000, "price": 700, "discount": 6, "shipped": START,
                                   "committed": START + 1, "received": START + 2, "mode": "MAIL"}),
                              (2000, {"quantity": 5000, "price": 0, "discount": 5, "shipped": START + 9,
                                      "committed": END, "received": END - 1, "mode": "SHIP"})):
            t.lineitem[begin:begin + 1000] = [x._replace(**values) for x in t.lineitem[begin:begin + 1000]]
        buyer = t.customer[0].key
        t.orders[:300] = [o._replace(customer=buyer, status="F", day=START, priority="2-HIGH") for o in t.orders[:300]]
        t.customer[:20] = [c._replace(phone="13-1", balance=10**6) for c in t.customer[:20]]
        t.sizes = {"lineitem": [1000, 1000, 1000, len(t.lineitem) - 3000], "orders": [300, 600],
                   "customer": [20, len(t.customer) - 20]}
        for required in (False, True):
            t.options = {"required": required, "dictionary": True, "codec": "none"}
            t.write(self.root)
            self.check_all(t)
            changes = 0
            for name in TABLES:
                path = self.root / f"{name}.parquet"
                before = pq.read_table(path)
                changes += without_index_bits(path)
                self.assertTrue(pq.read_table(path).equals(before))
            self.assertEqual(changes, 2 * 7 + 4 + 2)
            self.check_all(t)

    def test_column_types(self):
        t = small_tables(orders=200)
        others = {pa.int64(): [pa.int32(), pa.uint64()], pa.date32(): [pa.int32(), pa.timestamp("ms")],
                  pa.decimal128(15, 2): [pa.decimal128(9, 2), pa.decimal128(18, 4), pa.decimal128(38, 2), pa.float64()],
                  pa.string(): [pa.large_string(), pa.binary()]}
        for name in TABLES:
            t.write(self.root)
            whole = table(name, getattr(t, name))
            for field in whole.schema:
                for kind in others[field.type]:
                    at = whole.column_names.index(field.name)
                    column = whole.column(at).cast(kind)
                    write_table(self.root / f"{name}.parquet", whole.set_column(at, field.name, column))
                    for query, reads in READS.items():
                        with self.subTest(column=field.name, kind=str(kind), plan=query.__name__):
                            self.check(t, query, may_decline=field.name in reads.split())

    def test_dates(self):
        # Dates far apart, and bounds outside of them. Q12 and others store days as 16-bit numbers for each row group.
        t = small_tables(orders=400)
        near = [line._replace(shipped=min(line.shipped, START), committed=min(line.committed, START),
                              received=min(line.received, START)) for line in t.lineitem]
        t.sizes["lineitem"] = [len(near) - 100, 100]
        for days in (65535, 65536, 10**6):
            for column in ("shipped", "committed", "received"):
                t.lineitem = near[:]
                t.lineitem[7] = near[7]._replace(**{column: START - days})
                t.lineitem[-7] = near[-7]._replace(**{column: START + days - 100})
                t.write(self.root)
                for query in PLANS:
                    with self.subTest(days=days, column=column, plan=query.__name__):
                        self.check(t, query, may_decline=days > 65535 and query in (q04, q12, q21))
        t = small_tables(orders=400)
        t.write(self.root)
        earliest, latest = -2**31, 2**31 - 1
        for start, end in ((earliest, latest), (earliest, START), (START, latest), (START, START), (END, START),
                           (START, START + 1), (START, START + 65540), (latest, latest), (earliest, earliest)):
            with self.subTest(start=start, end=end):
                for query in (q04, q06, q12):
                    self.check(t, query, start, end)

    def test_q13_words(self):
        # Of ten comments, the customer has the first one on one order, the next one on two, then four, and so on.
        # So the number of a customer's orders says which comments the plan excludes.
        rng = random.Random(6)
        for first, second in (("special", "requests"), ("requests", "special"), ("aba", "ab"), ("ab", "aba"),
                              ("a", "a"), ("a", "q"), ("é", "e"), ("", "a"), ("ab", ""), ("", ""), ("x" * 70, "yz"),
                              ("z", "x" * 70)):
            both, either = first + second, [first, second]
            comments = [both, second + first, first, second, f"{first} {second}", first + first, second + second,
                        first[:-1] + second, first + second[:-1], first + second[1:], first + both, both[1:], both[:-1],
                        "", " ", both + ".", "." + both, first + "." * 63 + second, first + "." * 64 + second,
                        first + "." * 5000 + second, second + "." * 5000 + first, "." * 97, "." * 96 + first,
                        # Two neighbours, of which one has the first word and the other one the second.
                        "." + first, second + ".", "." + first[:-1], both[len(first[:-1]):] + "."]
            comments += ["".join(rng.choices([*either, first[1:], second[:-1], ".", "é"], k=rng.randrange(9)))
                         for _ in range(63)]
            t = Tables()
            t.customer = [Customer(k, "", "", 0) for k in range(1, 11)]
            orders = [(i // 10 + 1, text) for i, text in enumerate(comments) for _ in range(1 << i % 10)]
            orders += [(10, text) for text in comments[23:27]]
            rng.shuffle(orders)
            # The words are at the very end of the page.
            orders += [(10, text) for text in (*comments[23:27], both)]
            t.orders = [Order(i, customer, "O", 0, 0, "", text) for i, (customer, text) in enumerate(orders, 1)]
            for sizes, few_values in ((None, False), (None, True), (split(rng, len(orders)), False)):
                t.sizes["orders"], t.options["dictionary"] = sizes, few_values
                with self.subTest(first=first, second=second, groups=sizes and len(sizes), dictionary=few_values):
                    self.check_after_writing(t, q13, first, second)

    def test_q13_customers(self):
        t = Tables()
        t.customer = [Customer(k, "", "", 0) for k in (3, 70, 71, 5000, 900000)]
        # Customers that the table does not have, at the ends of the range of keys and outside of it.
        customers = [3, 3, 70, 5000, 1, 2, 4, 899999, 900001, 2**32 + 3, 2**62, 0, -1, -3] * 9
        t.orders = [Order(i, k, "O", 0, 0, "", "special requests" if i % 5 == 0 else "")
                    for i, k in enumerate(customers, 1)]
        self.check_after_writing(t, q13)
        # The plan counts up to 1,023 orders per customer.
        for count, decline in ((1023, False), (1024, True), (70000, True)):
            t.orders = [Order(i, 70, "O", 0, 0, "", "") for i in range(1, count + 1)]
            with self.subTest(orders=count):
                self.check_after_writing(t, q13, may_decline=decline)
        # A customer that occurs twice has two rows in the result.
        t.orders = t.orders[:7]
        for second in (3, 70, 900000):
            for customers in ([Customer(second, "", "", 0), *t.customer], [*t.customer, Customer(second, "", "", 0)]):
                with self.subTest(second=second):
                    self.check_after_writing(t.changed(customer=customers), q13, may_decline=True)

    def large_orders(self, count, **fields):
        """Tables with so many orders of 301 units, each for its own customer, and one of 300 units."""
        t = Tables()
        names = iter(random.Random(7).sample(range(10**6), count + 1))
        for i in range(count + 1):
            key = 10 + 3 * i
            t.customer.append(Customer(i + 1, f"Customer {next(names)}", "13-1", 0))
            t.orders.append(Order(key, i + 1, "F", 1000, START, "5-LOW", "")._replace(
                **{name: value(i) for name, value in fields.items()}))
            t.lineitem += [Line(key, 1, 5000, 100, 5, START, START, START, "AIR")] * 6
            if i:
                t.lineitem.append(t.lineitem[-1]._replace(quantity=100))
        return t

    def test_q18_limit(self):
        rng = random.Random(8)
        few, days = [10**13 - 1, 5, 0, -7], [START, START + 1]
        for count, prices in ((0, few), (1, few), (99, few), (100, few), (101, few), (1000, few), (1000, [5]),
                              (150, range(10**6))):
            t = self.large_orders(count, price=lambda i: rng.choice(prices), day=lambda i: rng.choice(days))
            for shuffled in (False, True):
                if shuffled:
                    rng.shuffle(t.orders)
                    rng.shuffle(t.customer)
                t.sizes = {"orders": split(rng, count + 1), "customer": split(rng, count + 1)}
                with self.subTest(orders=count, prices=len(prices), shuffled=shuffled):
                    self.assertEqual(len(self.check_after_writing(t, q18)), min(count, 100))
                    # The number of units has to be larger than the threshold.
                    self.assertEqual(self.check(t, q18, 301), [])
                    self.assertEqual(len(self.check(t, q18, 0)), min(count + 1, 100))

    def test_q18_customers(self):
        t = self.large_orders(200, price=lambda i: 1000 - i)
        # The order at place 100 is listed, and the one after it is not.
        listed, other = t.orders[100].customer, t.orders[101].customer
        for customer, decline in ((listed, True), (other, False)):
            for name, customers in (("missing", [c for c in t.customer if c.key != customer]),
                                    ("twice", [*t.customer, Customer(customer, "Another", "", 0)])):
                with self.subTest(customer=name, listed=decline):
                    changed = t.changed(customer=customers)
                    changed.write(self.root)
                    # Without the order of quantity 300, which does not count.
                    self.check(changed, q18, may_decline=decline)
        # Keys that are equal in their lower bits, or that no table of the plan has room for.
        far = {5: 2**40, 6: 2**16 + 7, 7: -(2**62), 8: 2 * 2**16 + 7}
        t = t.changed(customer=[c._replace(key=far.get(c.key, c.key)) for c in t.customer],
                      orders=[o._replace(customer=far.get(o.customer, o.customer)) for o in t.orders])
        self.check_after_writing(t, q18)

    def test_q18_unsorted_orders(self):
        # The plan looks for the listed orders by a binary search if their keys ascend, which its lanes check in parts
        # of 65,536 orders. Two neighbours change places at the border of two parts, or one of them occurs twice.
        t = Tables()
        t.customer = [Customer(1, "Customer 1", "", 0), Customer(2, "Customer 2", "", 0)]
        orders = [Order(k, 1, "F", k, START, "", "") for k in range(1, 70001)]
        t.lineitem = [Line(k, 1, 25500, 100, 5, START, START, START, "AIR") for k in (5, 65536, 65537, 70000)] * 2
        t.lineitem.sort()
        a, b = orders[65535:65537]
        for middle, decline in (((a, b), False), ((b, a), False), ((a, a._replace(customer=2)), True)):
            t.orders = [*orders[:65535], *middle, *orders[65537:]]
            with self.subTest(middle=middle):
                self.assertGreater(len(self.check_after_writing(t, q18, may_decline=decline) or range(9)), 3)

    def test_q18_quantities(self):
        t = small_tables()
        order = t.lineitem[len(t.lineitem) // 2].order
        for quantity, decline in ((25500, False), (0, False), (25600, True), (150, True), (-100, True), (10**14, True)):
            lines = [line._replace(quantity=quantity) if line.order == order else line for line in t.lineitem]
            for few_values in (True, False):
                t.options["dictionary"] = few_values
                with self.subTest(quantity=quantity, dictionary=few_values):
                    self.check_after_writing(t.changed(lineitem=lines), q18, may_decline=decline)
                    self.check(t.changed(lineitem=lines), q06, may_decline=quantity % 100 != 0)
                    self.check(t.changed(lineitem=lines), q21)

    def test_q21_every_small_order(self):
        # Orders of up to three lines, by two suppliers of the nation and one of another, each late or not.
        t = Tables()
        t.supplier = [Supplier(1, "A", 1), Supplier(2, "B", 0), Supplier(3, "C", 1)]
        kinds = [(supplier, late) for supplier in (1, 2, 3) for late in (0, 1)]
        for status in "FOP":
            for size in (1, 2, 3):
                for lines in itertools.product(kinds, repeat=size):
                    t.orders.append(Order(len(t.orders) + 1, 1, status, 0, START, "5-LOW", ""))
                    t.lineitem += [Line(len(t.orders), supplier, 100, 100, 5, START, START, START + late, "AIR")
                                   for supplier, late in lines]
        self.assertEqual(len(self.check_after_writing(t, q21)), 2)
        for nation in ("ALGERIA", "VIETNAM", "SAUDI", "SAUDI ARABIA ", ""):
            with self.subTest(nation=nation):
                self.check(t, q21, nation)

    def test_q21_unknown_suppliers(self):
        # They are other suppliers of an order, and may be late, but are never listed. The last one's key has the same
        # lower 32 bits as that of a supplier who would be.
        t = small_tables(orders=600)
        known = next(s.key for s in t.supplier if s.nation == 1)
        expected = q21(t)
        for key in (0, -1, 99, 10**9, 2**32 + known, known - 2**32):
            lines = [line._replace(supplier=key) if i % 4 == 0 else line for i, line in enumerate(t.lineitem)]
            with self.subTest(key=key):
                self.assertNotEqual(self.check_after_writing(t.changed(lineitem=lines), q21), expected)

    def test_q21_limit(self):
        rng = random.Random(9)
        for suppliers, most in ((99, 3), (100, 3), (101, 3), (400, 1), (400, 4), (400, 400)):
            t = Tables()
            names = rng.sample(range(10**6), suppliers + 1)
            t.supplier = [Supplier(k * 5, f"Supplier {names[k]}", 1 if k else 0) for k in range(suppliers + 1)]
            rng.shuffle(t.supplier)
            for k in range(1, suppliers + 1):
                for _ in range(rng.randint(1, most)):
                    key = len(t.orders) + 1
                    t.orders.append(Order(key, 1, "F", 0, START, "5-LOW", ""))
                    t.lineitem += [Line(key, k * 5, 100, 100, 5, START, START, START + 1, "AIR"),
                                   Line(key, 0, 100, 100, 5, START, START, START, "AIR")]
            t.supplier = [s for s in t.supplier if s.key]
            t.sizes = {"supplier": split(rng, suppliers), "orders": split(rng, len(t.orders))}
            with self.subTest(suppliers=suppliers, most=most):
                self.assertEqual(len(self.check_after_writing(t, q21)), min(suppliers, 100))

    def test_q22_threshold(self):
        balances = {
            "equal to the average": [100, 100, 100],
            "around the average": [99, 100, 101],
            "average with a fraction": [1, 1, 2, 3],
            "with negative ones": [-500, 0, 10, 20, 30],
            "none positive": [-1, 0, -5],
            "large": [10**15 - 1, 10**15 - 2, 10**15 - 3, 1],
            "one": [7],
        }
        for name, values in balances.items():
            for repeated in (1, 700):
                t = Tables()
                values = values * repeated
                t.customer = [Customer(i, "", f"{CODES[i % 7]}-1", value) for i, value in enumerate(values, 1)]
                # Balances of customers with other codes, or without any, do not count. In the file, a "3" follows the
                # phone number "1", as the length of the next one.
                t.customer += [Customer(len(values) + 1 + i, "", phone, 10**6) for i, phone in
                               enumerate(("99-1", "1", "3" * ord("3"), "", "3-13", "é13", " 13", "31"))]
                for orders in ([], [Order(1, 1, "F", 0, START, "5-LOW", "")],
                               [Order(k, k, "F", 0, START, "5-LOW", "") for k in range(2, len(values), 3)]):
                    with self.subTest(balances=name, customers=len(values), orders=len(orders)):
                        self.check_after_writing(t.changed(orders=orders), q22)

    def test_q22_largest_sum(self):
        large = [10**15 - 1] * 9223
        for more, fits in ((2**63 - 1 - sum(large), True), (2**63 - sum(large), False)):
            t = Tables()
            t.customer = [Customer(i, "", "13-1", value) for i, value in enumerate([*large, more, *[1] * 20000], 1)]
            t.write(self.root)
            with self.subTest(fits=fits):
                if fits:
                    self.assertEqual(self.check(t, q22), [("13", 9224, 2**63 - 1)])
                else:
                    self.assertRaises(ma.NativeError, self.rows, q22)

    def test_q22_customers(self):
        # Orders of customers that are not there, with keys next to the known ones, far away, or not positive.
        t = Tables()
        t.customer = [Customer(k, "", f"{CODES[k % 7]}-1", 100 + k) for k in range(1, 1000) if k % 3]
        t.orders = [Order(i, k, "F", 0, START, "5-LOW", "") for i, k in
                    enumerate([*range(-70, 2000, 13), 2**32 + 995, 2**63 - 1, -2**63, 0, 3, 1000, 1024], 1)]
        self.check_after_writing(t, q22)
        # Two customers with one key are two rows, and both have the orders of that key.
        self.check_after_writing(t.changed(customer=t.customer + t.customer[-300:]), q22)

    def test_q06_prices(self):
        t = small_tables()
        for name, price, decline in (("largest", 2**32 - 1, False), ("too large", 2**32, True), ("zero", 0, False),
                                     ("much too large", 10**15 - 1, True), ("negative", -1, True)):
            for chosen in (True, False):  # whether the row qualifies
                line = t.lineitem[3]._replace(price=price, shipped=START, discount=6 if chosen else 4, quantity=100)
                with self.subTest(price=name, chosen=chosen):
                    self.check_after_writing(t.changed(lineitem=[*t.lineitem, line]), q06,
                                             may_decline=decline and chosen)
        # A sum of many large amounts, which needs more than 32 bits in every group of threads.
        line = line._replace(price=2**32 - 1, discount=7)
        self.check_after_writing(t.changed(lineitem=[line] * 70000), q06)

    def test_unknown_priorities(self):
        # Q12 counts them as low ones. Q4 does not know them, but only looks at the orders of the wanted days.
        t = small_tables()
        for name in ("", "1-URGEN", "1-URGENT ", "5-LOWER", "é"):
            for wanted in (True, False):
                orders = [o._replace(priority=name) if i % 5 == 0 and (START <= o.day < END) == wanted else o
                          for i, o in enumerate(t.orders)]
                with self.subTest(priority=name, wanted=wanted):
                    self.check_after_writing(t.changed(orders=orders), q04, may_decline=wanted)
                    self.check(t.changed(orders=orders), q12)

    def test_q12_modes(self):
        t = small_tables(orders=600)
        modes = itertools.cycle(["MAIL", "SHIP", "MAI", "MAILS", "", "ship", "é" * 100, "SHI", "M"])
        t.lineitem = [line._replace(mode=mode) for line, mode in zip(t.lineitem, modes)]
        self.assertEqual(len(self.check_after_writing(t, q12)), 2)


if __name__ == "__main__":
    unittest.main()
