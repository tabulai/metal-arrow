"""Fused Q2, Q11, Q14 to Q17, Q19 and Q20 on many kinds of tables, against the same queries in plain Python.

A table is a dict of columns. Money and quantities are in hundredths and dates in days, as in the files.
"""

from collections import Counter, defaultdict
from decimal import Decimal
import io
from itertools import pairwise
from pathlib import Path
import random
import tempfile
import unittest

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import metal_arrow as ma
from metal_arrow import _tpch_fused as tf
from metal_arrow.parquet import _plugin
from parquet_join import join
from tpch_tables import SINGLE_PAGES

START, END = 9374, 9404  # the days of a query; the last one is not part of it


def rows(table, *columns):
    return zip(*(table[c] for c in columns))


def by_key(pairs):
    out = defaultdict(list)
    for key, value in pairs:
        out[key].append(value)
    return out


def q02(db, size, suffix, region):
    regions = [k for k, name in rows(db["region"], "r_regionkey", "r_name") if name == region]
    nations = by_key((k, name) for k, name, r in rows(db["nation"], "n_nationkey", "n_name", "n_regionkey")
                     for _ in range(regions.count(r)))
    suppliers = by_key((k, (nation, *rest)) for k, n, *rest in rows(
        db["supplier"], "s_suppkey", "s_nationkey", "s_acctbal", "s_name", "s_address", "s_phone", "s_comment")
        for nation in nations[n])
    makers = by_key((k, maker) for k, maker, s, kind in rows(db["part"], "p_partkey", "p_mfgr", "p_size", "p_type")
                    if s == size and kind.endswith(suffix))
    offers = [(row, *o) for row, o in enumerate(rows(db["partsupp"], "ps_partkey", "ps_suppkey", "ps_supplycost"))
              if makers[o[0]] and suppliers[o[1]]]
    lowest = {}
    for _, part, _, cost in offers:
        lowest[part] = min(cost, lowest.get(part, cost))
    found = [((-balance, nation, name, part, row), (balance, name, nation, part, maker, *rest))
             for row, part, supplier, cost in offers if cost == lowest[part]
             for maker in makers[part] for nation, balance, name, *rest in suppliers[supplier]]
    return [row for _, row in sorted(found)[:100]]


def q11(db, nation, divisor):
    keys = [k for k, name in rows(db["nation"], "n_nationkey", "n_name") if name == nation]
    suppliers = Counter()
    for k, n in rows(db["supplier"], "s_suppkey", "s_nationkey"):
        suppliers[k] += keys.count(n)
    value = Counter()
    for part, supplier, cost, available in rows(
            db["partsupp"], "ps_partkey", "ps_suppkey", "ps_supplycost", "ps_availqty"):
        value[part] += cost * available * suppliers[supplier]
    limit = sum(value.values())
    return [(part, Decimal(v).scaleb(-2)) for part, v in sorted(value.items(), key=lambda r: (-r[1], r[0]))
            if v * divisor > limit]


def sold(db, start, end, key):
    """The key and the discounted price of each line of these days."""
    return ((k, price * (100 - discount)) for k, price, discount, day in rows(
        db["lineitem"], key, "l_extendedprice", "l_discount", "l_shipdate") if start <= day < end)


def q14(db, prefix, start, end):
    kinds = by_key((k, kind.startswith(prefix)) for k, kind in rows(db["part"], "p_partkey", "p_type"))
    amounts = [(amount, promo) for part, amount in sold(db, start, end, "l_partkey") for promo in kinds[part]]
    total = sum(amount for amount, _ in amounts)
    return [(100 * sum(amount * promo for amount, promo in amounts) / total if total else None,)]


def q15(db, start, end):
    revenue = Counter()
    for supplier, amount in sold(db, start, end, "l_suppkey"):
        revenue[supplier] += amount
    best = max(revenue.values(), default=None)
    found = [(k, row, *who) for row, (k, *who) in enumerate(
        rows(db["supplier"], "s_suppkey", "s_name", "s_address", "s_phone")) if k in revenue and revenue[k] == best]
    return [(k, *who, best) for k, _, *who in sorted(found)]


def q16(db, brand, prefix, sizes, first, second):
    complaints = {k for k, text in rows(db["supplier"], "s_suppkey", "s_comment")
                  if first in text and second in text[text.index(first) + len(first):]}
    groups = by_key((k, group) for k, *group in rows(db["part"], "p_partkey", "p_brand", "p_type", "p_size")
                    if group[0] != brand and not group[1].startswith(prefix) and group[2] in sizes)
    suppliers = defaultdict(set)
    for part, supplier in rows(db["partsupp"], "ps_partkey", "ps_suppkey"):
        for group in groups[part]:
            if supplier not in complaints:
                suppliers[tuple(group)].add(supplier)
    return sorted(((*group, len(found)) for group, found in suppliers.items()), key=lambda r: (-r[3], r[:3]))


def q17(db, brand, container):
    parts = Counter(k for k, *kind in rows(db["part"], "p_partkey", "p_brand", "p_container")
                    if kind == [brand, container])
    lines = by_key((k, line) for k, *line in rows(db["lineitem"], "l_partkey", "l_quantity", "l_extendedprice")
                   if k in parts)
    # Less than a fifth of the average quantity of the part.
    prices = [price * parts[k] for k, some in lines.items() for quantity, price in some
              if 5 * quantity * len(some) < sum(q for q, _ in some)]
    return [(sum(prices) / 700 if prices else None,)]


def q19(db, small, medium, large, bounds):
    boxes = ("SM CASE", "SM BOX", "SM PACK", "SM PKG"), ("MED BAG", "MED BOX", "MED PKG", "MED PACK"), (
        "LG CASE", "LG BOX", "LG PACK", "LG PKG")
    clauses = list(zip((small, medium, large), boxes, bounds[::2], bounds[1::2], (5, 10, 15)))
    parts = by_key((k, part) for k, *part in rows(db["part"], "p_partkey", "p_brand", "p_container", "p_size"))
    amounts = [price * (100 - discount) for k, quantity, price, discount, mode, how in rows(
        db["lineitem"], "l_partkey", "l_quantity", "l_extendedprice", "l_discount", "l_shipmode", "l_shipinstruct")
        if mode in ("AIR", "AIR REG") and how == "DELIVER IN PERSON" for brand, box, size in parts[k]
        if any(brand == b and box in some and 100 * low <= quantity <= 100 * high and 1 <= size <= largest
               for b, some, low, high, largest in clauses)]
    return [(sum(amounts) if amounts else None,)]


def q20(db, prefix, start, end, nation):
    nations = [k for k, name in rows(db["nation"], "n_nationkey", "n_name") if name == nation]
    parts = {k for k, name in rows(db["part"], "p_partkey", "p_name") if name.startswith(prefix)}
    shipped = by_key(((part, k), quantity) for part, k, quantity, day in rows(
        db["lineitem"], "l_partkey", "l_suppkey", "l_quantity", "l_shipdate") if start <= day < end)
    suppliers = {k for k, part, available in rows(db["partsupp"], "ps_suppkey", "ps_partkey", "ps_availqty")
                 if part in parts and (part, k) in shipped and 200 * available > sum(shipped[part, k])}
    return sorted(tuple(who) for k, n, *who in rows(db["supplier"], "s_suppkey", "s_nationkey", "s_name", "s_address")
                  if k in suppliers for _ in range(nations.count(n)))


QUERIES = {
    q02: (15, "BRASS", "EUROPE"),
    q11: ("GERMANY", 100),
    q14: ("PROMO", START, END),
    q15: (START, END),
    q16: ("Brand#45", "MEDIUM POLISHED", [15, 1, 5, 50], "Customer", "Complaints"),
    q17: ("Brand#23", "MED BOX"),
    q19: ("Brand#12", "Brand#23", "Brand#34", [1, 11, 10, 20, 20, 30]),
    q20: ("forest", START, END, "GERMANY"),
}
READERS = {"region": (q02,), "nation": (q02, q11, q20), "supplier": (q02, q11, q15, q16, q20),
           "part": (q02, q14, q16, q17, q19, q20), "partsupp": (q02, q11, q16, q20),
           "lineitem": (q14, q15, q17, q19, q20)}
MONEY = {"s_acctbal", "ps_supplycost", "l_quantity", "l_extendedprice", "l_discount"}
INT32 = {"r_regionkey", "n_nationkey", "n_regionkey", "s_nationkey", "p_size", "ps_availqty"}
TEXT = {"r_name", "n_name", "s_name", "s_address", "s_phone", "s_comment", "p_name", "p_mfgr", "p_brand", "p_type",
        "p_container", "l_shipmode", "l_shipinstruct"}
NATIONS = ["GERMANY", "FRANCE", "RUSSIA", "JAPAN", "CHINA", "KENYA"]
TYPES = ["STANDARD POLISHED BRASS", "MEDIUM POLISHED TIN", "PROMO BRASS", "PROMO", "", "BRASS", "ÜBER BRASS",
         "MEDIUM POLISHE", "BRASS PROMO"]


def words(rng, *some, longest=12):
    return "".join(rng.choices(some, k=rng.choice((0, 1, 2, 5, longest))))


def some_keys(rng, count):
    """Keys without gaps, with small gaps or anywhere, in order or not."""
    keys = rng.choice((range(1, count + 1), range(1, 3 * count + 1), range(1, 1 << 20), range(70_000, 70_001 + count)))
    keys = sorted(rng.sample(keys, count))
    return keys if rng.random() < 0.5 else rng.sample(keys, count)


def random_tables(rng, parts=300, suppliers=40, lines=2000):
    """What every plan has to answer for: the keys of parts, suppliers and nations are positive and occur once."""
    nations = rng.sample(range(25), len(NATIONS))
    s_keys, p_keys = some_keys(rng, suppliers), some_keys(rng, parts)
    # With few different balances and costs, many rows are equal in all that Q2 sorts by.
    balances = rng.choice((range(3), range(-99_999, 1_000_000), range(-10**14, 10**14)))
    costs = rng.choice((range(1, 4), range(1 << 31)))
    prices = rng.choice((range(3), range(90_000, 10_494_950), (0, (1 << 32) - 1)))
    days = rng.choices(rng.choice(((START - 1, START, END - 1, END), range(START - 90, END + 90))), k=lines)
    if rng.random() < 0.5:
        days.sort()  # many row groups have no line of the wanted days
    # Some offers have no part, no supplier or neither, and some lines no offer.
    offers = {(p, s) for p in p_keys for s in rng.sample(s_keys, min(suppliers, rng.randint(0, 6)))}
    offers |= {(rng.randint(1, 1 << 21), rng.randint(1, max(s_keys))) for _ in range(rng.choice((1, 30)))}
    offers = rng.sample(sorted(offers), len(offers))
    far = (0, -1, -(1 << 63), (1 << 63) - 1, (1 << 32) + p_keys[0], max(p_keys) + 1)
    pairs = [rng.choice(offers) if rng.random() < 0.9 else (rng.choice((*far, *p_keys)), rng.randint(1, max(s_keys)))
             for _ in range(lines)]
    return {
        "region": {"r_regionkey": [2, 0, 1], "r_name": ["EUROPE", "ASIA", "AFRICA"]},
        "nation": {"n_nationkey": nations, "n_name": [*NATIONS], "n_regionkey": [2, 2, 2, 0, 0, 7]},
        "supplier": {
            "s_suppkey": s_keys,
            "s_name": [f"Supplier {rng.randrange(suppliers)}" for _ in s_keys],
            "s_address": [words(rng, "street ", "ñ", "x" * 100) for _ in s_keys],
            "s_nationkey": rng.choices([*nations, 24], k=suppliers),
            "s_phone": [words(rng, "1", "-", "23") for _ in s_keys],
            "s_acctbal": rng.choices(balances, k=suppliers),
            "s_comment": [words(rng, "Customer", "Complaints", "Cust", "omer", "Comp", "laints", " the ", "ü")
                          for _ in s_keys],
        },
        "part": {
            "p_partkey": p_keys,
            "p_name": [rng.choice(("forest", "fores", "dark forest")) + words(rng, " red", "é") for _ in p_keys],
            "p_mfgr": rng.choices(["Manufacturer#1", "Manufacturer#2", "", "M" * 50], k=parts),
            "p_brand": rng.choices(["Brand#12", "Brand#23", "Brand#34", "Brand#45", "Brand#4", ""], k=parts),
            "p_type": rng.choices(TYPES, k=parts),
            "p_size": rng.choices([15, 15, 15, 0, 1, 5, 6, 10, 11, 16, 50, 271], k=parts),
            "p_container": rng.choices(["SM CASE", "SM PKG", "MED BAG", "MED BOX", "MED BOX", "LG CASE", "LG PACK",
                                        "JUMBO BOX", "LG", ""], k=parts),
        },
        "partsupp": {
            "ps_partkey": [p for p, _ in offers],
            "ps_suppkey": [s for _, s in offers],
            "ps_availqty": [rng.randint(0, rng.choice((3, 100, 65_535))) for _ in offers],
            "ps_supplycost": rng.choices(costs, k=len(offers)),
        },
        "lineitem": {
            "l_partkey": [p for p, _ in pairs],
            "l_suppkey": [s for _, s in pairs],
            "l_quantity": [100 * rng.randint(1, rng.choice((3, 50, 254))) for _ in pairs],
            "l_extendedprice": rng.choices(prices, k=lines),
            "l_discount": rng.choices((0, 5, 10, 99), k=lines),
            "l_shipdate": days,
            "l_shipmode": rng.choices(["AIR", "AIR", "AIR REG", "REG AIR", "MAIL", "AI"], k=lines),
            "l_shipinstruct": rng.choices(["DELIVER IN PERSON"] * 3 + ["NONE", "DELIVER IN PERSON "], k=lines),
        },
    }


def small_tables():
    """Three suppliers, three parts and few enough lines to do the sums by hand."""
    return {
        "region": {"r_regionkey": [1], "r_name": ["EUROPE"]},
        "nation": {"n_nationkey": [3, 4], "n_name": ["GERMANY", "FRANCE"], "n_regionkey": [1, 1]},
        "supplier": {"s_suppkey": [1, 2, 3], "s_name": ["one", "two", "three"], "s_address": ["a", "b", "c"],
                     "s_nationkey": [3, 3, 4], "s_phone": ["1", "2", "3"], "s_acctbal": [500, 500, 700],
                     "s_comment": ["", "", ""]},
        "part": {"p_partkey": [1, 2, 3], "p_name": ["forest", "forest", "green"], "p_mfgr": ["m", "m", "n"],
                 "p_brand": ["Brand#23", "Brand#12", "Brand#34"], "p_type": ["PROMO BRASS", "BRASS", "PROMO"],
                 "p_size": [5, 5, 15], "p_container": ["MED BOX", "SM BOX", "LG BOX"]},
        "partsupp": {"ps_partkey": [1, 1, 2, 2, 3], "ps_suppkey": [1, 2, 1, 2, 3], "ps_availqty": [9, 9, 9, 9, 9],
                     "ps_supplycost": [10, 10, 10, 10, 10]},
        "lineitem": {"l_partkey": [1, 1, 1, 2, 3], "l_suppkey": [1, 1, 2, 1, 3],
                     "l_quantity": [100, 2000, 1500, 500, 2500], "l_extendedprice": [700, 800, 900, 1000, 400],
                     "l_discount": [0, 0, 5, 0, 50], "l_shipdate": [START, START, END - 1, START, START],
                     "l_shipmode": ["AIR"] * 5, "l_shipinstruct": ["DELIVER IN PERSON"] * 5},
    }


def as_arrow(table, required=False, integers=None):
    """Numbers without a scale have the type `integers`, or else 64 bits if they are keys and 32 if they are not."""
    columns = {}
    for name, values in table.items():
        if name in MONEY:
            # The unscaled numbers as they are, because they may be larger than Decimal would allow for.
            raw = b"".join(v.to_bytes(16, "little", signed=True) for v in values)
            columns[name] = pa.Array.from_buffers(pa.decimal128(18, 2), len(values), [None, pa.py_buffer(raw)])
        elif name == "l_shipdate":
            columns[name] = pa.array(values, pa.int32()).cast(pa.date32())
        elif name in TEXT:
            columns[name] = pa.array(values, pa.string())
        else:
            small = name in INT32 and all(-(1 << 31) <= v < 1 << 31 for v in values)
            columns[name] = pa.array(values, integers or (pa.int32() if small else pa.int64()))
    return pa.table(columns, pa.schema([pa.field(k, v.type, not required) for k, v in columns.items()]))


# Every chunk becomes one page of values, after a dictionary if it has one.
ONE_PAGE = {"compression": "zstd", "use_dictionary": False, "store_decimal_as_integer": True,
            "data_page_size": 1 << 24, "write_batch_size": 1 << 20, "dictionary_pagesize_limit": 1 << 24,
            **SINGLE_PAGES}


def split(rng, count):
    """Sizes of row groups. Some are empty or have a single row."""
    cuts = rng.choices(range(count + 1), k=rng.randrange(8))
    cuts += [min(cut + 1, count) for cut in cuts if rng.random() < 0.3]
    return [end - begin for begin, end in pairwise((0, *sorted(cuts), count))]


def spoil(rng, table, column, value):
    """Puts the value at some places of a column."""
    for _ in range(rng.choice((1, 3, 50))):
        table[column][rng.randrange(len(table[column]))] = value


def again(rng, table, **changes):
    """Repeats some rows at random places, with other values in some columns."""
    for _ in range(5):
        count = len(next(iter(table.values())))
        row, place = rng.randrange(count), rng.randrange(count)
        for name, column in table.items():
            column.insert(place, rng.choice(changes[name]) if name in changes else column[row])


FAR = (0, -1, -(1 << 63), (1 << 63) - 1, 1 << 33, 1 << 26)
LONG = "ä" * 50_000
# Tables that are odd in one way: where, how, and the plans that may leave them to the general engine. All
# others must answer.
ODD = {
    "regions twice": ("region", again, {}, {q02}),
    "nations twice": ("nation", again, {}, {q02, q11, q20}),
    "suppliers twice": ("supplier", again, {"s_comment": ["", "Customer Complaints"]}, {q02, q11, q20}),
    "parts twice": ("part", again, {"p_type": TYPES, "p_size": [15]}, {q02, q14, q16, q17, q19}),
    "offers twice": ("partsupp", again, {"ps_supplycost": [0, 1], "ps_availqty": [0, 9999]}, {q20}),
    "nations with one name": ("nation", spoil, ("n_name", "GERMANY"), {q20}),
    "far supplier": ("supplier", spoil, ("s_suppkey", *FAR), {q02, q11, q15, q16, q20}),
    "far part": ("part", spoil, ("p_partkey", *FAR), {q02, q14, q16, q17, q19, q20}),
    "far part of an offer": ("partsupp", spoil, ("ps_partkey", *FAR), {q11}),
    "far supplier of an offer": ("partsupp", spoil, ("ps_suppkey", *FAR), {q16}),
    "far supplier of a line": ("lineitem", spoil, ("l_suppkey", *FAR), {q15}),
    "sizes": ("part", spoil, ("p_size", -1, 256, 257, 256 + 15, (1 << 31) - 1, -(1 << 31)), set()),
    "costs": ("partsupp", spoil, ("ps_supplycost", -1, -5000, 1 << 31, 10**17), {q11}),
    "available": ("partsupp", spoil, ("ps_availqty", -1, 65_536, (1 << 31) - 1, -(1 << 31)), {q11}),
    "far more available": ("partsupp", spoil, ("ps_availqty", 1 << 62, (1 << 63) - 1, -(1 << 63), 1 << 32), {q11}),
    "quantities": ("lineitem", spoil, ("l_quantity", 50, 150, -100, 25_500, 25_600, 10**12), {q17, q19, q20}),
    "no quantity": ("lineitem", spoil, ("l_quantity", 0), {q20}),
    "prices": ("lineitem", spoil, ("l_extendedprice", -1, 1 << 32, 10**17), {q14, q15, q17, q19}),
    "discounts": ("lineitem", spoil, ("l_discount", -1, 100, 101, 256, 1 << 32), {q14, q15, q19}),
    "long addresses": ("supplier", spoil, ("s_address", LONG), set()),
    "long comments": ("supplier", spoil, ("s_comment", LONG, f"Customer{LONG}Complaints", f"{LONG}Complaints"), set()),
    "long types": ("part", spoil, ("p_type", f"PROMO{LONG}BRASS", f"{LONG}PROMO"), set()),
    "long names": ("part", spoil, ("p_name", f"forest{LONG}", LONG), set()),
}


class PlanTests(unittest.TestCase):
    """Runs the plans on the files in self.root and compares with the queries above."""

    def setUp(self):
        ctx = ma.get_context()
        if not ctx.metal or not hasattr(_plugin(ctx.lib), "metal_arrow_tpch_q20"):
            self.skipTest("requires the Metal TPC-H fused routes")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def answer(self, query, *arguments):
        table = getattr(tf, f"try_tpch_{query.__name__}")(self.root, *(arguments or QUERIES[query]))
        return None if table is None else list(zip(*table.to_pydict().values()))

    def check(self, db, *queries, may_decline=(), arguments=QUERIES):
        for query in queries or QUERIES:
            with self.subTest(query=query.__name__, arguments=arguments[query]):
                got, expected = self.answer(query, *arguments[query]), query(db, *arguments[query])
                if got is None and query in may_decline:
                    continue
                self.assertIsNotNone(got, "unexpected fallback to the general plan")
                if query in (q14, q17) and expected[0][0] and got[0][0]:
                    self.assertAlmostEqual(got[0][0] / expected[0][0], 1, places=12)
                else:
                    self.assertEqual(got, expected)


class PartsTests(PlanTests):
    def write(self, db, *, required=False, integers=None, row_groups={}, **options):
        for name, table in db.items():
            pq.write_table(as_arrow(table, required, integers), self.root / f"{name}.parquet",
                           **{"row_group_size": row_groups.get(name), **ONE_PAGE, **options})

    def write_at_random(self, rng, db):
        """The columns of each row group have a dictionary or not, and are compressed or not."""
        for name, table in db.items():
            table = as_arrow(table, required=rng.random() < 0.3)
            files, begin = [], 0
            for size in split(rng, table.num_rows):
                files.append(io.BytesIO())
                pq.write_table(table.slice(begin, size), files[-1], **{
                    **ONE_PAGE, "compression": rng.choice(("zstd", "zstd", "none")),
                    "use_dictionary": [c for c in table.column_names if rng.random() < 0.5]})
                begin += size
            path = self.root / f"{name}.parquet"
            path.write_bytes(join([file.getvalue() for file in files]))
            # The GPU must never get a file that is not valid.
            self.assertTrue(pq.read_table(path).equals(table))

    def test_random_tables(self):
        found = Counter()
        for seed in range(40):
            with self.subTest(seed=seed):
                rng = random.Random(seed)
                db = random_tables(rng)
                self.write_at_random(rng, db)
                self.check(db)
                found.update(q for q, arguments in QUERIES.items() if q(db, *arguments) not in ([], [(None,)]))
        # The random tables are of use for all of the queries.
        self.assertGreater(min(found[query] for query in QUERIES), 20)

    def test_other_arguments(self):
        # Also words that every text has or none, sizes that occur twice, limits beyond the values, and no days.
        for seed in range(24):
            with self.subTest(seed=seed):
                rng = random.Random(seed)
                db = random_tables(rng)
                self.write_at_random(rng, db)
                start = rng.choice((START - 90, START, END))
                days = start, start + rng.choice((-1, 0, 1, 30, 1000))
                nation = rng.choice(("GERMANY", "KENYA", "GERMAN", ""))
                self.check(db, arguments={
                    q02: (rng.choice((15, 271, 0, -1)), rng.choice(("", "S", "BRASS", "ÜBER BRASS")),
                          rng.choice(("ASIA", "EUROPE", ""))),
                    q11: (nation, rng.choice((1, 3, 1000, 1 << 62))),
                    q14: (rng.choice(("", "B", "PROMO B", "PROMO" * 9)), *days),
                    q15: days,
                    q16: (rng.choice(("Brand#4", "", "Brand#45x")), rng.choice(("", "P", "MEDIUM POLISHED TIN")),
                          rng.choice(([15], [1, 15, 15, 0], [*range(20, 52)])), rng.choice(("C", "ü", "omerC")),
                          rng.choice(("t", "", "Complaints"))),
                    q17: (rng.choice(("Brand#23", "", "Brand#4")), rng.choice(("MED BOX", "", "LG"))),
                    q19: (*rng.choices(("Brand#12", "Brand#23", "", "Brand"), k=3),
                          rng.choices((0, 1, 3, 50, 254, 255, 256, 1 << 30), k=6)),
                    q20: (rng.choice(("", "f", "forest red", "dark")), *days, nation),
                }, may_decline=() if nation in NATIONS else {q11})

    def test_odd_tables(self):
        for name, (table, change, how, may_decline) in ODD.items():
            # Each odd value has tables of its own, because a plan may decline for one and miss another. It is in
            # plain pages the first time and in dictionaries the second time.
            column, *values = how if change is spoil else ("", None, None)
            for seed, value in enumerate(2 * values):
                with self.subTest(odd=name, seed=seed, value=str(value)[:20]):
                    rng = random.Random(f"{name} {seed}")
                    db = random_tables(rng, parts=100, suppliers=20, lines=1000)
                    if change is again:
                        again(rng, db[table], **how)
                    else:
                        spoil(rng, db[table], column, value)
                    self.write(db, row_group_size=150, use_dictionary=seed >= len(values))
                    self.check(db, *READERS[table], may_decline=may_decline)

    def test_tables_with_one_row_or_none(self):
        # Without suppliers or nations, the offers and lines have suppliers beyond the largest key.
        declines = {"supplier": {q02, q11, q15, q16}, "nation": {q02, q11}, "part": {q02}, "partsupp": {q02, q11}}
        for name in ("region", "nation", "supplier", "part", "partsupp", "lineitem"):
            for size in (0, 1):
                with self.subTest(table=name, size=size):
                    db = random_tables(random.Random(size), parts=50, suppliers=10, lines=300)
                    db[name] = {column: values[:size] for column, values in db[name].items()}
                    self.write(db)
                    self.check(db, may_decline=declines.get(name, ()))

    def test_part_keys_that_occur_twice(self):
        # Each line counts once for every part with its key. The rows are in one row group or in two.
        for size in (4, 3):
            with self.subTest(row_group_size=size):
                db = small_tables()
                for values in db["part"].values():
                    values.append(values[0])
                self.write(db, row_group_size=size)
                self.check(db, may_decline={q02, q14, q17, q19})

    def test_offers_that_occur_twice(self):
        # Only one of the two is more than half of what was shipped, which is enough.
        for available in ([1, 1000], [1000, 1]):
            with self.subTest(available=available):
                db = small_tables()
                db["partsupp"].update(ps_partkey=[1, 1, 1, 3, 3], ps_suppkey=[1, 1, 2, 3, 3],
                                      ps_availqty=[*available, 0, 9, 9])
                self.assertEqual(q20(db, *QUERIES[q20]), [("one", "a")])
                self.write(db)
                self.check(db, may_decline={q20})

    def test_highest_revenue_of_unknown_suppliers(self):
        # The highest revenue counts even if its supplier is not in the table. Then there is no result.
        for supplier, other in ((0, 2), (-1, 2), (1 << 40, 2), (4, 2), (4, 5)):
            with self.subTest(supplier=supplier, other=other):
                db = small_tables()
                db["supplier"]["s_suppkey"][1] = other
                db["lineitem"]["l_suppkey"][3], db["lineitem"]["l_extendedprice"][3] = supplier, 1 << 31
                self.assertEqual(q15(db, START, END), [])
                self.write(db)
                # The plan has room for the keys from 1 to the largest one in the table.
                self.check(db, q15, may_decline={q15} if other == 2 else ())

    def test_clauses_with_the_same_brand(self):
        db = small_tables()
        db["part"].update(p_brand=["a"] * 3, p_size=[10, 5, 15])
        self.write(db)
        for brands in ("aaa", "aab", "baa", "aba", "abb", "bbb"):
            with self.subTest(brands=brands):
                arguments = *brands, [5, 5, 15, 20, 25, 25]
                self.assertEqual(self.answer(q19, *arguments), q19(db, *arguments))
        # A bound below 0 leaves out no quantity or all of them.
        arguments = *"aaa", [-1, 5, 15, -1, 25, 25]
        self.assertIn(self.answer(q19, *arguments), (None, q19(db, *arguments)))

    def test_lines_without_quantity(self):
        # An offer is more than half of the nothing that was shipped, but not if there is no line at all.
        db = small_tables()
        for day in (START, END):
            with self.subTest(day=day):
                db["lineitem"].update(l_partkey=[2] * 5, l_quantity=[0, 0, 100, 0, 0],
                                      l_shipdate=[START, START, END, day, day])
                self.write(db)
                self.check(db, q20, may_decline={q20})

    def test_lines_that_cost_nothing(self):
        # A revenue of 0 can be the highest one, and a sum of 0 is not the same as no line.
        for column, value in (("l_extendedprice", 0), ("l_discount", 100)):
            with self.subTest(column=column):
                db = small_tables()
                db["lineitem"][column] = [value] * 5
                self.assertEqual((len(q15(db, *QUERIES[q15])), q19(db, *QUERIES[q19])), (3, [(0,)]))
                self.write(db)
                self.check(db, q14, q15, q17, q19, may_decline={q14, q15, q19} if value else ())

    def test_nations_with_the_same_name(self):
        db = small_tables()
        db["nation"]["n_name"] = ["GERMANY", "GERMANY"]
        for name in ("partsupp", "lineitem"):
            for column, value in {"ps_partkey": 1, "l_partkey": 1, "ps_availqty": 1000}.items():
                if column in db[name]:
                    db[name][column][4] = value
        self.assertIn(("three", "c"), q20(db, *QUERIES[q20]))
        self.write(db)
        self.check(db, q11, q20, may_decline={q20})

    def test_many_nations(self):
        # Q2 has room for 254 nations of the region.
        for count in (254, 255):
            with self.subTest(count=count):
                rng = random.Random(count)
                keys = rng.sample(range(4097), count + 50)
                db = random_tables(rng, suppliers=1000)
                db["nation"] = {"n_nationkey": keys, "n_regionkey": [2] * count + [0] * 50,
                                "n_name": ["GERMANY", *(f"NATION {rng.randrange(99)}" for _ in keys[1:])]}
                db["supplier"]["s_nationkey"] = rng.choices([*keys, keys[0], keys[count - 1]], k=1000)
                db["part"]["p_size"] = [15] * len(db["part"]["p_size"])
                self.write(db)
                self.check(db, q02, q11, q20, may_decline={q02} if count > 254 else ())

    def test_ties_and_limits(self):
        # Q2 finds far more than 100 rows, and many are equal in everything that it sorts by.
        for seed in range(6):
            with self.subTest(seed=seed):
                rng = random.Random(seed)
                db = random_tables(rng, parts=400, suppliers=12, lines=1)
                db["part"].update(p_size=[15] * 400, p_type=["BRASS"] * 400)
                db["supplier"].update(s_nationkey=rng.choices(db["nation"]["n_nationkey"][:2], k=12),
                                      s_name=rng.choices(["same", "other"], k=12),
                                      s_acctbal=rng.choices([-1, 0, 1], k=12))
                db["partsupp"]["ps_supplycost"] = rng.choices([1, 2], k=len(db["partsupp"]["ps_partkey"]))
                self.write(db, row_group_size=rng.choice((100, 5000)))
                self.assertEqual(len(q02(db, *QUERIES[q02])), 100)
                self.check(db, q02)

    def test_values_at_a_threshold(self):
        db = small_tables()
        # Of 1000 or 1001 in all, 100 is not above a tenth, and 101 is.
        for most in (700, 701):
            db["partsupp"].update(ps_partkey=[4, 5, 6, 7, 5], ps_suppkey=[1, 2, 1, 2, 3],
                                  ps_availqty=[100, 101, 99, most, 5000], ps_supplycost=[1] * 5)
            self.write(db)
            self.assertEqual(self.answer(q11, "GERMANY", 10), [(7, Decimal(most) / 100), (5, Decimal("1.01"))])
            self.assertEqual(self.answer(q11, "GERMANY", 1), [])
        # Three suppliers have the same revenue, in one line and in two. Their rows are not in the order of the keys.
        db["supplier"] = {column: values[::-1] for column, values in db["supplier"].items()}
        db["lineitem"].update(l_suppkey=[3, 1, 1, 2, 2], l_extendedprice=[100, 100, 100, 30, 70],
                              l_discount=[0, 50, 50, 0, 0])
        self.write(db)
        self.assertEqual(self.answer(q15), [(k, name, address, str(k), 10_000) for k, name, address in (
            (1, "one", "a"), (2, "two", "b"), (3, "three", "c"))])
        # The average is 5 or 5 1/3, and the first line has 1.
        for most, expected in ((900, None), (1000, 1.0)):
            db["lineitem"].update(l_partkey=[1, 1, 1, 2, 2], l_quantity=[100, 500, most, 100, 100],
                                  l_extendedprice=[700] * 5)
            self.write(db)
            self.assertEqual(self.answer(q17), [(expected,)])
        # Half of the 7 that were shipped is 3 1/2, and half of 8 is 4. Twice the last number has 64 bits.
        for available, shipped, found in ((3, 700, False), (4, 700, True), (4, 800, False), (5, 800, True),
                                          (1 << 62, 800, True)):
            db["partsupp"].update(ps_partkey=[1] * 5, ps_suppkey=[1, 2, 3, 4, 5], ps_availqty=[available] * 5)
            db["lineitem"].update(l_partkey=[1] * 5, l_suppkey=[1, 1, 1, 3, 3],
                                  l_quantity=[shipped - 100, 100, 2500, 100, 100],
                                  l_shipdate=[START, END - 1, END, START, START])
            self.write(db)
            self.assertEqual(self.answer(q20), [("one", "a")] if found else [])

    def test_sums_near_the_limit(self):
        # The value of all offers in Q11 needs 63, 64 or 65 bits.
        for offers in (65_500, 65_600, 131_100):
            with self.subTest(offers=offers):
                db = small_tables()
                db["partsupp"] = {"ps_partkey": range(1, offers + 1), "ps_suppkey": [1, 2] * (offers // 2),
                                  "ps_availqty": [65_535] * offers, "ps_supplycost": [(1 << 31) - 1] * offers}
                bits = (65_535 * ((1 << 31) - 1) * offers).bit_length()
                self.assertEqual(bits, 63 + offers // 65_550)
                self.write(db)
                for divisor in (offers, offers + 1):  # no part or every part is above the limit
                    self.check(db, q11, may_decline={q11} if bits > 63 else (),
                               arguments={q11: ("GERMANY", divisor)})

    def test_many_suppliers_of_a_part(self):
        # Q20 has room for eight suppliers of the nation for each part.
        for count in (7, 8, 9, 300):
            with self.subTest(count=count):
                keys, each, some = [*range(1, count + 1)], [1] * count, [*map(str, range(count))]
                db = small_tables()
                db["supplier"] = {"s_suppkey": keys, "s_name": some, "s_address": some, "s_nationkey": [3] * count,
                                  "s_phone": some, "s_acctbal": keys, "s_comment": some}
                db["partsupp"] = {"ps_partkey": each, "ps_suppkey": keys, "ps_availqty": keys, "ps_supplycost": each}
                db["lineitem"] = {"l_partkey": each, "l_suppkey": keys[::-1], "l_quantity": [1000] * count,
                                  "l_extendedprice": keys, "l_discount": each, "l_shipdate": [START] * count,
                                  "l_shipmode": some, "l_shipinstruct": some}
                self.write(db)
                self.check(db, may_decline={q20} if count > 8 else ())

    def test_words_in_comments(self):
        # Each supplier offers one part, which is alone in its group. So the result tells who has complaints.
        rng = random.Random(16)
        keys = range(1, 1501)
        pieces = (["a", "b", "ab", "aba"], ["ü", "a", "x" * 70, "b"],
                  ["Customer", "Complaints", "Customer Complaints", " the ", "s", "Custom", "er", "Complaint"])
        db = {
            "part": {"p_partkey": keys, "p_brand": ["Brand#1"] * 1500, "p_type": [f"TYPE {k:04}" for k in keys],
                     "p_size": [15] * 1500},
            "partsupp": {"ps_partkey": keys, "ps_suppkey": keys},
            "supplier": {"s_suppkey": keys, "s_comment": [words(rng, *rng.choice(pieces), longest=40) for _ in keys]},
        }
        # Some words overlap, are longer than most comments or than what is compared at once, or are empty.
        pairs = (("ab", "ba"), ("aba", "aba"), ("b", "b"), ("abaababa", "a"), ("Customer", "Complaints"),
                 ("Customer", "s"), ("Complaint", "Customer"), ("ü", "üa"), ("x" * 65, "xb"), ("a", "x" * 140),
                 ("", "ab"), ("ab", ""), ("", ""))
        for options in ({}, {"row_group_size": 100}, {"row_group_size": 3, "compression": "none"},
                        {"use_dictionary": True}):
            self.write(db, **options)
            for pair in pairs:
                with self.subTest(words=pair, **options):
                    arguments = "Brand#2", "none", [15], *pair
                    self.assertEqual(self.answer(q16, *arguments), q16(db, *arguments))

    def test_many_groups_of_parts(self):
        # Hundreds of types, and parts with hundreds of suppliers, some of them several times.
        rng = random.Random(4)
        keys = range(1, 4001)
        offers = [(rng.choice(keys[:rng.choice((10, 4000))]), rng.randint(1, 700)) for _ in range(30_000)]
        db = {
            "part": {"p_partkey": keys, "p_brand": [f"Brand#{rng.randrange(9)}" for _ in keys],
                     "p_type": [f"TYPE {rng.randrange(700)}" for _ in keys], "p_size": rng.choices(range(40), k=4000)},
            "partsupp": {"ps_partkey": [p for p, _ in offers], "ps_suppkey": [s for _, s in offers]},
            "supplier": {"s_suppkey": range(1, 701), "s_comment": rng.choices(["bad", "", "", ""], k=700)},
        }
        for options in ({}, {"row_group_size": 500, "use_dictionary": True}):
            with self.subTest(**options):
                self.write(db, **options)
                arguments = "Brand#3", "TYPE 5", [*range(8, 40)], "b", "d"
                self.assertEqual(self.answer(q16, *arguments), q16(db, *arguments))

    def test_pages_for_the_gpu(self):
        # With enough row groups the GPU takes pages of columns that have no definition levels. With levels,
        # the pages of so few rows are left to the CPU, and the plans have fewer dispatches.
        def count():
            return ma.get_context().counters()["gpu_dispatches"]
        for size in (1, 9, 40):
            db = random_tables(random.Random(size), parts=1500, suppliers=60, lines=1000 * size)
            row_groups = {"lineitem": size, "partsupp": len(db["partsupp"]["ps_partkey"]) // 300}
            dispatches = defaultdict(list)
            for required in (False, True):
                self.write(db, required=required, row_groups=row_groups)
                for query in (q02, q11, q14, q15, q17, q19, q20):
                    with self.subTest(size=size, required=required):
                        before = count()
                        self.check(db, query)
                        dispatches[query].append(count() - before)
            for query, (without, with_gpu) in dispatches.items():
                self.assertGreater(with_gpu, without, query.__name__)

    def test_refusals_while_the_gpu_decodes(self):
        # One chunk has a codec that the plans do not read. A lane finds out while others wait for its row group
        # and the GPU decodes. The call after it gets the same memory, and must be right.
        db = random_tables(random.Random(9), parts=1500, suppliers=60, lines=5400)
        groups = {"lineitem": 9, "partsupp": 12}
        self.write(db, required=True, row_groups=groups)
        for name, column in [(name, column) for name in groups for column in db[name]]:
            table, path = as_arrow(db[name], required=True), self.root / f"{name}.parquet"
            size, whole, parts = groups[name], path.read_bytes(), []
            middle = table.num_rows // size // 2 * size
            for begin, end, codec in ((0, middle, "zstd"), (middle, middle + size, "gzip"),
                                      (middle + size, table.num_rows, "zstd")):
                parts.append(io.BytesIO())
                pq.write_table(table.slice(begin, end - begin), parts[-1], row_group_size=size, **{
                    **ONE_PAGE, "compression": {c: codec if c == column else "zstd" for c in table.column_names}})
            odd = join([part.getvalue() for part in parts])
            self.assertTrue(pq.read_table(io.BytesIO(odd)).equals(table))
            for query in READERS[name]:
                with self.subTest(column=column):
                    path.write_bytes(odd)
                    self.check(db, query, may_decline={query})
                    path.write_bytes(whole)
                    self.check(db, query)

    def test_too_many_labels(self):
        # Q2 numbers the makers of its parts and Q16 the types. There may be no more than 4096 of each.
        db = random_tables(random.Random(3), parts=6000, suppliers=60, lines=1)
        for column, count, declines in (("p_mfgr", 4000, ()), ("p_mfgr", 6000, {q02}), ("p_type", 4000, ()),
                                        ("p_type", 6000, {q16})):
            labels = [f"{k % count} BRASS" for k in range(6000)]
            for size in (100, 6000):
                with self.subTest(column=column, count=count, row_group_size=size):
                    changed = {**db, "part": {**db["part"], "p_size": [15] * 6000, column: labels}}
                    self.write(changed, required=True, row_groups={"part": size, "partsupp": 40})
                    self.check(changed, q02, q16, may_decline=declines)

    def test_layouts_of_other_writers(self):
        db = random_tables(random.Random(7))
        # Keys that also fit into 32 bits.
        db["lineitem"]["l_partkey"] = [k if abs(k) < 1 << 31 else 0 for k in db["lineitem"]["l_partkey"]]
        small_pages = {"data_page_size": 256, "write_batch_size": 16}
        for may_decline, options in (
                ((), {"data_page_version": "2.0"}), ((), {"compression": "snappy"}), ((), small_pages),
                ((), {"store_decimal_as_integer": False}), ((), {**small_pages, "dictionary_pagesize_limit": 100}),
                ((), {**small_pages, "dictionary_pagesize_limit": 100, "data_page_version": "2.0",
                      "compression": "snappy", "store_decimal_as_integer": False}),
                (QUERIES, {"compression": "gzip"}), (QUERIES, {"write_statistics": False}),
                (QUERIES, {"integers": pa.int32()}), (QUERIES, {"integers": pa.int64()})):
            for dictionary in (False, True):
                with self.subTest(dictionary=dictionary, **options):
                    self.write(db, row_group_size=700, **{"use_dictionary": dictionary, **options})
                    self.check(db, may_decline=may_decline)

    def test_missing_values_decline(self):
        class Watched(dict):
            """A table that knows which of its columns were read."""
            used = frozenset()

            def __getitem__(self, column):
                self.used |= {column}
                return super().__getitem__(column)

        rng = random.Random(8)
        db = random_tables(rng, parts=100, suppliers=20, lines=500)
        self.write(db)
        for query, arguments in QUERIES.items():
            watched = {name: Watched(table) for name, table in db.items()}
            query(watched, *arguments)
            for name, column in [(name, column) for name in db for column in sorted(watched[name].used)]:
                with self.subTest(query=query.__name__, column=column):
                    path = self.root / f"{name}.parquet"
                    whole, table = path.read_bytes(), as_arrow(db[name])
                    missing = rng.randrange(table.num_rows)
                    there = pa.array([row != missing for row in range(table.num_rows)])
                    table = table.set_column(table.column_names.index(column), column,
                                             pc.if_else(there, table[column], None))
                    pq.write_table(table, path, **ONE_PAGE)
                    self.assertIsNone(self.answer(query))
                    path.write_bytes(whole)


if __name__ == "__main__":
    unittest.main()
