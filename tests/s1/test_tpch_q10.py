"""Zero-revenue groups in the fused Q3 and Q10 order joins."""

from datetime import date
from decimal import Decimal
from pathlib import Path
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

import metal_arrow as ma
from metal_arrow import _tpch_fused as tf
from metal_arrow.parquet import _plugin
from tpch_tables import SINGLE_PAGES


def _decimal(*values):
    return pa.array([Decimal(v) for v in values], pa.decimal128(15, 2))


def _day(year, month, day):
    return (date(year, month, day) - date(1970, 1, 1)).days


class FusedRevenueTests(unittest.TestCase):
    def setUp(self):
        ctx = ma.get_context()
        if not ctx.metal or not hasattr(_plugin(ctx.lib), "metal_arrow_tpch_q10"):
            self.skipTest("requires the Metal TPC-H fused routes")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

        # These order keys collide in both small hash tables. Customers span
        # consecutive bitmap words, including the last bit of the first word.
        keys = [1, 592, 1255, 3193, 6575]
        customers = [1, 31, 32, 33, 64]
        self.write("nation", n_nationkey=[0], n_name=["ALGERIA"])
        self.write(
            "customer",
            c_custkey=customers, c_mktsegment=["BUILDING"] * 5,
            c_name=[f"C{ck}" for ck in customers], c_acctbal=_decimal(*(["1.00"] * 5)),
            c_nationkey=[0] * 5, c_address=["Home"] * 5, c_phone=["10-1"] * 5, c_comment=["ok"] * 5,
        )
        self.write(
            "orders",
            o_orderkey=keys, o_custkey=customers, o_orderdate=[date(1993, 11, 1)] * 5,
            o_shippriority=[0] * 5,
        )
        # A mix of positive and zero items, a zero price, a full discount,
        # a filtered item, and another zero price at the highest customer key.
        self.write(
            "lineitem",
            l_orderkey=[1, *keys], l_returnflag=["R", "R", "R", "R", "N", "R"],
            l_shipdate=[date(1995, 3, 16)] * 4 + [date(1995, 3, 15), date(1995, 3, 16)],
            l_extendedprice=_decimal("1", "0", "0", "5", "7", "0"),
            l_discount=_decimal("0.05", "0", "0.05", "1", "0", "0"),
        )

    def write(self, name, **columns):
        pq.write_table(
            pa.table(columns), self.root / f"{name}.parquet", compression="zstd",
            store_decimal_as_integer=True, use_dictionary=False, **SINGLE_PAGES,
        )

    def test_q10_keeps_customers_with_zero_revenue(self):
        result = tf.try_tpch_q10(self.root, _day(1993, 10, 1), _day(1994, 1, 1))
        self.assertIsNotNone(result)
        self.assertEqual(result["c_custkey"].to_pylist(), [1, 31, 32, 64])
        self.assertEqual(result["c_name"].to_pylist(), ["C1", "C31", "C32", "C64"])
        self.assertEqual(result["revenue"].to_pylist(), [9500, 0, 0, 0])

    def test_q03_keeps_orders_with_zero_revenue(self):
        result = tf.try_tpch_q03(self.root, "BUILDING", _day(1995, 3, 15))
        self.assertIsNotNone(result)
        self.assertEqual(result["l_orderkey"].to_pylist(), [1, 592, 1255, 6575])
        self.assertEqual(result["revenue"].to_pylist(), [9500, 0, 0, 0])
