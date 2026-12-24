"""Fused Q2, Q11, Q14, Q15, Q17, Q19 and Q20 on millions of rows, against the same queries in plain Python.

As in the files of DuckDB, all columns are optional and each chunk is one Zstd page.
"""

from collections import defaultdict
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import metal_arrow as ma
import test_tpch_parts as parts
from test_tpch_parts import END, MONEY, ONE_PAGE, QUERIES, START, q02, q11, q14, q15, q17, q19, q20

ROWS = 8192  # in a row group: the least for which the GPU can skip the definition levels
OFFERS, LINES, SUPPLIERS = 128 * ROWS, 480 * ROWS, 3000


def text(rng, count, *labels):
    return pa.DictionaryArray.from_arrays(rng.integers(0, len(labels), count), pa.array(labels)).dictionary_decode()


def large_tables(rng):
    """Money in hundredths and dates in days. Each part has four offers, and a line has one of them."""
    count = OFFERS // 4
    keys, nations = np.arange(1, count + 1), range(25)
    offered = np.repeat(keys, 4)
    suppliers = (offered + np.tile(np.arange(4) * 751, count)) % SUPPLIERS + 1
    # Half of the lines are sorted by part. The keys of a few are above those of all parts.
    offers = rng.integers(0, OFFERS, LINES)
    offers[LINES // 2:].sort()
    return {name: pa.table(columns) for name, columns in {
        "region": {"r_regionkey": range(5), "r_name": ["EUROPE", "ASIA", "AFRICA", "AMERICA", "EUROPA"]},
        "nation": {"n_nationkey": nations, "n_name": ["GERMANY", *(f"NATION {k}" for k in nations[1:])],
                   "n_regionkey": [k % 5 for k in nations]},
        "supplier": {
            "s_suppkey": np.arange(1, SUPPLIERS + 1), "s_name": [f"Supplier {k}" for k in range(SUPPLIERS)],
            "s_address": text(rng, SUPPLIERS, "a", "bb", "ccc"), "s_nationkey": rng.integers(0, 25, SUPPLIERS),
            "s_phone": text(rng, SUPPLIERS, "1", "2"), "s_acctbal": rng.integers(-99_999, 999_999, SUPPLIERS),
            "s_comment": text(rng, SUPPLIERS, "x", "y")},
        "part": {
            "p_partkey": keys, "p_name": text(rng, count, "forest", "forest red", "fores", "dark forest"),
            "p_mfgr": text(rng, count, "Manufacturer#1", "Manufacturer#2"), "p_size": rng.integers(1, 51, count),
            "p_brand": text(rng, count, *(f"Brand#{k}" for k in range(11, 36))),
            "p_type": text(rng, count, "PROMO BRASS", "PROMO TIN", "MEDIUM BRASS", "MEDIUM TIN"),
            "p_container": text(rng, count, *(a + b for a in ("SM", "MED", "LG", "JUMBO") for b in (" BOX", " PKG")))},
        "partsupp": {
            "ps_partkey": offered, "ps_suppkey": suppliers, "ps_availqty": rng.integers(1, 51, OFFERS),
            "ps_supplycost": rng.integers(100, 100_001, OFFERS)},
        "lineitem": {
            "l_partkey": offered[offers] + count * (rng.random(LINES) < 0.01), "l_suppkey": suppliers[offers],
            "l_quantity": 100 * rng.integers(1, 51, LINES), "l_extendedprice": rng.integers(90_000, 10_494_950, LINES),
            "l_discount": rng.integers(0, 11, LINES), "l_shipdate": rng.integers(START - 500, START + 500, LINES),
            "l_shipmode": text(rng, LINES, "AIR", "AIR REG", "MAIL", "SHIP", "RAIL", "FOB", "TRUCK"),
            "l_shipinstruct": text(rng, LINES, "DELIVER IN PERSON", "NONE", "COLLECT COD", "TAKE BACK RETURN")},
    }.items()}


def rows_that_matter(db):
    """The tables without most of the rows that none of the queries looks at, as lists."""
    part, lines, offers = db["part"], db["lineitem"], db["partsupp"]
    small = pc.less_equal(part["p_size"], 15)
    boxes = part.filter(pc.or_(small, pc.equal(part["p_container"], "MED BOX")))
    boxes = boxes.filter(pc.is_in(boxes["p_brand"], pa.array(["Brand#12", "Brand#23", "Brand#34"])))["p_partkey"]
    days = pc.and_(pc.greater_equal(lines["l_shipdate"], START), pc.less(lines["l_shipdate"], END))
    germans = db["supplier"].filter(pc.equal(db["supplier"]["s_nationkey"], 0))["s_suppkey"]
    brass = part.filter(pc.equal(part["p_size"], 15))["p_partkey"]
    return {name: table.to_pydict() for name, table in {
        **db, "lineitem": lines.filter(pc.or_(days, pc.is_in(lines["l_partkey"], boxes))),
        "partsupp": offers.filter(pc.or_(pc.is_in(offers["ps_suppkey"], germans),
                                         pc.is_in(offers["ps_partkey"], brass))),
    }.items()}


def as_stored(table):
    """The types of the files, all optional."""
    columns = {}
    for name in table.column_names:
        values = table[name].combine_chunks()
        if name in MONEY:
            low = values.to_numpy()
            both = pa.py_buffer(np.stack([low, low >> 63], axis=1))  # 128 bits, the upper half with the sign only
            values = pa.Array.from_buffers(pa.decimal128(15, 2), len(low), [None, both])
        elif name == "l_shipdate":
            values = values.cast(pa.int32()).cast(pa.date32())
        elif name in parts.INT32:
            values = values.cast(pa.int32())
        columns[name] = values
    return pa.table(columns)


class LargePartsTests(parts.PlanTests):
    def test_pages_for_the_gpu(self):
        # A few large pages are left to the CPU. Of many small ones the GPU decodes a part, with more dispatches.
        db = large_tables(np.random.default_rng(1))
        some = rows_that_matter(db)
        def count():
            return ma.get_context().counters()["gpu_dispatches"]
        dispatches = defaultdict(list)
        for size in (1 << 20, ROWS):
            for name, table in db.items():
                pq.write_table(as_stored(table), self.root / f"{name}.parquet", row_group_size=size, **{
                    **ONE_PAGE, "use_dictionary": [name for name in table.column_names if not name.endswith(
                        ("partkey", "suppkey", "supplycost", "extendedprice"))]})
            for query in (q02, q11, q14, q15, q17, q19, q20):
                with self.subTest(row_group_size=size):
                    before = count()
                    self.check(some, query, arguments={**QUERIES, q11: ("GERMANY", 20_000)})
                    dispatches[query].append(count() - before)
        for query, (without, with_gpu) in dispatches.items():
            self.assertGreater(with_gpu, without, query.__name__)

    def test_sum_of_32_bits(self):
        # The quantities of a part at one supplier add up to 2^32 - 1, and then to more than the GPU can count.
        for name, table in {
            "nation": {"n_nationkey": [0], "n_name": ["CANADA"]}, "part": {"p_partkey": [1], "p_name": ["forest"]},
            "supplier": {"s_suppkey": [1], "s_nationkey": [0], "s_name": ["one"], "s_address": ["here"]},
            "partsupp": {"ps_partkey": [1], "ps_suppkey": [1], "ps_availqty": [1000]},
        }.items():
            pq.write_table(parts.as_arrow(table), self.root / f"{name}.parquet", **ONE_PAGE)
        lines = as_stored(pa.table({name: np.full(1 << 20, value) for name, value in {
            "l_partkey": 1, "l_suppkey": 1, "l_quantity": 25_500, "l_shipdate": START}.items()}))
        most = 0xffffffff // 255
        for count, expected in ((most, []), (most + 1, None)):
            with self.subTest(lines=count):
                with pq.ParquetWriter(self.root / "lineitem.parquet", lines.schema, **ONE_PAGE) as file:
                    for begin in range(0, count, len(lines)):
                        file.write_table(lines.slice(0, count - begin))
                self.assertEqual(self.answer(q20, "forest", START, END, "CANADA"), expected)


if __name__ == "__main__":
    unittest.main()
