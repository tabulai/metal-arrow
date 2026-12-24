"""All 22 fused TPC-H plans on files with the page layouts of other writers.

The tables have so many rows that one row group of PyArrow holds more than a lane reads at once. What the plans answer
for the layout of DuckDB, which the other tests check against plain Python, they have to answer for every layout.
"""

from datetime import date
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from bench.tpch import metal_common, metal_q01_06, metal_q07_12, metal_q13, metal_q13_22, metal_q16, metal_q18, rewrite
import metal_arrow as ma
from metal_arrow.parquet import _plugin
from tpch_tables import DAY, MONEY, SINGLE_PAGES, array

PLANS = {n: getattr(module, f"q{n:02d}") for module, numbers in (
    (metal_q01_06, range(1, 7)), (metal_q07_12, range(7, 13)), (metal_q13_22, (14, 15, 17, 19, 20, 21, 22)),
    (metal_q13, (13,)), (metal_q16, (16,)), (metal_q18, (18,))) for n in numbers}
NATIONS = ("ALGERIA", "ARGENTINA", "BRAZIL", "CANADA", "EGYPT", "ETHIOPIA", "FRANCE", "GERMANY", "INDIA", "INDONESIA",
           "IRAN", "IRAQ", "JAPAN", "JORDAN", "KENYA", "MOROCCO", "MOZAMBIQUE", "PERU", "CHINA", "ROMANIA",
           "SAUDI ARABIA", "VIETNAM", "RUSSIA", "UNITED KINGDOM", "UNITED STATES")
REGION_OF = (0, 1, 1, 1, 4, 0, 3, 3, 2, 2, 4, 4, 2, 4, 0, 0, 0, 1, 2, 3, 4, 2, 3, 3, 1)
SUPPLIERS, CUSTOMERS, PARTS, ORDERS = 500, 9000, 34_000, 140_000  # there are four offers for each part
FIRST_DAY, LAST_DAY = ((date(year, 1, 1) - date(1970, 1, 1)).days for year in (1992, 1999))


def tables(rng):
    def text(count, *labels):
        return pa.DictionaryArray.from_arrays(rng.integers(0, len(labels), count), pa.array(labels)).dictionary_decode()

    def comments(count, *words):
        """Up to 80 letters, of which some begin with one of the words."""
        ends = np.cumsum(rng.integers(0, 81, count + 1, np.int32), dtype=np.int32)
        letters = rng.choice(np.frombuffer(b"abcdefgh ", np.uint8), ends[-1])
        for word in words:
            for start in rng.choice(ends[:-1], count // 50):
                letters[start:start + len(word)] = np.frombuffer(word.encode(), np.uint8)[:len(letters) - start]
        return pa.StringArray.from_buffers(count, pa.py_buffer(ends), pa.py_buffer(letters))

    def money(low, high, count):
        return array(rng.integers(low, high, count), MONEY)

    def labels(prefix, keys):
        return pa.array([f"{prefix}#{key:09}" for key in keys])

    suppliers, customers, parts = (np.arange(1, count + 1) for count in (SUPPLIERS, CUSTOMERS, PARTS))
    nation = rng.integers(0, 25, CUSTOMERS)
    offered = np.repeat(parts, 4)
    offers = (offered + np.tile(np.arange(4) * 129, PARTS)) % SUPPLIERS + 1
    # The benchmark uses eight of every 32 keys. A few orders have the most lines and the largest quantities.
    order = np.arange(ORDERS)
    keys, ordered = order // 8 * 32 + order % 8 + 1, rng.integers(FIRST_DAY, LAST_DAY - 150, ORDERS)
    count = np.where(order % 5000 == 77, 7, rng.integers(1, 4, ORDERS))
    line = np.repeat(order, count)
    offer = rng.integers(0, len(offers), len(line))
    shipped = ordered[line] + rng.integers(1, 122, len(line))
    quantity = np.where(count[line] == 7, 50, rng.integers(1, 51, len(line)))
    return {
        "region": {"r_regionkey": np.arange(5), "r_name": ["AFRICA", "AMERICA", "ASIA", "EUROPE", "MIDDLE EAST"]},
        "nation": {"n_nationkey": np.arange(25), "n_name": NATIONS, "n_regionkey": REGION_OF},
        "supplier": {
            "s_suppkey": suppliers, "s_name": labels("Supplier", suppliers), "s_address": comments(SUPPLIERS),
            "s_nationkey": rng.integers(0, 25, SUPPLIERS), "s_phone": labels("Phone", suppliers),
            "s_acctbal": money(-99_999, 1_000_000, SUPPLIERS),
            "s_comment": comments(SUPPLIERS, "Customer bad Complaints")},
        "customer": {
            "c_custkey": customers, "c_name": labels("Customer", customers), "c_address": comments(CUSTOMERS),
            "c_nationkey": nation, "c_phone": [f"{10 + n}-{k}" for n, k in zip(nation, customers)],
            "c_acctbal": money(-99_999, 1_000_000, CUSTOMERS),
            "c_mktsegment": text(CUSTOMERS, "AUTOMOBILE", "BUILDING", "FURNITURE", "HOUSEHOLD", "MACHINERY"),
            "c_comment": comments(CUSTOMERS)},
        "part": {
            "p_partkey": parts, "p_name": text(PARTS, "forest red", "dark green", "green blue", "white", "forest"),
            "p_mfgr": text(PARTS, *(f"Manufacturer#{k}" for k in range(1, 6))),
            "p_brand": text(PARTS, *(f"Brand#{k}" for k in (12, 23, 34, 45))),
            "p_type": text(PARTS, "ECONOMY ANODIZED STEEL", "PROMO BRASS", "MEDIUM POLISHED TIN", "SMALL PLATED BRASS"),
            "p_size": pa.array(rng.integers(1, 51, PARTS), pa.int32()),
            "p_container": text(PARTS, *(f"{size} {kind}" for size in ("SM", "MED", "LG") for kind in ("BOX", "PKG")))},
        "partsupp": {
            "ps_partkey": offered, "ps_suppkey": offers, "ps_availqty": pa.array(rng.integers(1, 100, len(offers))),
            "ps_supplycost": money(100, 100_001, len(offers))},
        "orders": {
            "o_orderkey": keys, "o_custkey": rng.integers(0, CUSTOMERS // 3, ORDERS) * 3 + 1,
            "o_orderstatus": text(ORDERS, "F", "O", "P"), "o_totalprice": money(100, 50_000_000, ORDERS),
            "o_orderdate": array(ordered, DAY),
            "o_orderpriority": text(ORDERS, "1-URGENT", "2-HIGH", "3-MEDIUM", "4-NOT SPECIFIED", "5-LOW"),
            "o_shippriority": pa.array(np.zeros(ORDERS, np.int32)),
            "o_comment": comments(ORDERS, "special requests", "special packages", "requests")},
        "lineitem": {
            "l_orderkey": keys[line], "l_partkey": offered[offer], "l_suppkey": offers[offer],
            "l_quantity": array(100 * quantity, MONEY), "l_extendedprice": money(90_000, 10_494_951, len(line)),
            "l_discount": money(0, 11, len(line)), "l_tax": money(0, 9, len(line)),
            "l_returnflag": text(len(line), "A", "N", "R"), "l_linestatus": text(len(line), "F", "O"),
            "l_shipdate": array(shipped, DAY),
            "l_commitdate": array(ordered[line] + rng.integers(30, 91, len(line)), DAY),
            "l_receiptdate": array(shipped + rng.integers(1, 31, len(line)), DAY),
            "l_shipinstruct": text(len(line), "DELIVER IN PERSON", "NONE", "COLLECT COD", "TAKE BACK RETURN"),
            "l_shipmode": text(len(line), "AIR", "AIR REG", "MAIL", "SHIP", "RAIL", "FOB", "TRUCK")},
    }


# How programs store the tables, and layouts that none of them has. Dictionaries give way to plain pages in the middle
# of large chunks, and pages end at other rows in each column.
def with_options(**options):
    return lambda source, path: pq.write_table(pq.read_table(source), path, **options)


LAYOUTS = {
    **rewrite.WRITERS,
    "version 2": with_options(data_page_version="2.0", compression="zstd", data_page_size=150_000),
    "version 2 with small dictionaries": with_options(
        data_page_version="2.0", dictionary_pagesize_limit=30_000, data_page_size=70_000, write_batch_size=500),
    "no compression": with_options(compression="none", data_page_size=300_000, store_decimal_as_integer=True),
    "small row groups": with_options(row_group_size=1000, compression="zstd"),
}
NEEDS = {"duckdb": "duckdb", "duckdb-zstd": "duckdb", "polars": "polars"}


class WriterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ctx = ma.get_context()
        if not ctx.metal or not hasattr(_plugin(ctx.lib), "metal_arrow_tpch_q22"):
            raise unittest.SkipTest("requires the Metal TPC-H fused routes")
        cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.source = cls.root / "source"
        cls.source.mkdir()
        for name, columns in tables(np.random.default_rng(1)).items():
            table = pa.table(columns)
            few = [column for column in table.column_names if len(table[column].unique()) < 3000]
            pq.write_table(table, cls.source / f"{name}.parquet", row_group_size=65_536, compression="zstd",
                           use_dictionary=few, store_decimal_as_integer=True, data_page_size=1 << 30, **SINGLE_PAGES)
        cls.expected = {n: cls.answer(n, cls.source) for n in PLANS}

    @staticmethod
    def answer(n, root):
        """What the fused plan answers, or None if it declines."""
        answer = PLANS[n](root, fused=True)
        return answer.to_pydict() if metal_common.take_route(n) == "fused" else None

    def test_the_tables_are_of_use(self):
        self.assertGreater(pq.read_metadata(self.source / "lineitem.parquet").num_rows, 4 * 65_536)
        for n, answer in self.expected.items():
            with self.subTest(query=n):
                self.assertIsNotNone(answer, "unexpected fallback to the general plan")
                self.assertTrue(all(len(column) and column[0] is not None for column in answer.values()))

    def test_every_layout(self):
        for name, write in LAYOUTS.items():
            if name in NEEDS and not find_spec(NEEDS[name]):
                continue
            target = self.root / name
            target.mkdir()
            for path in self.source.iterdir():
                write(path, target / path.name)
            for n in PLANS:
                with self.subTest(layout=name, query=n):
                    self.assertEqual(self.answer(n, target), self.expected[n])


if __name__ == "__main__":
    unittest.main()
