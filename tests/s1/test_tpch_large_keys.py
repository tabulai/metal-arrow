"""Fused TPC-H joins with SF100-sized order keys on a four-row lineitem table."""

from datetime import date
from pathlib import Path
import shutil
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

import metal_arrow as ma
from metal_arrow import _tpch_fused as tf
from metal_arrow.parquet import _plugin
from test_tpch_fused_routes import _dec, _write


def _jan1(year):
    return (date(year, 1, 1) - date(1970, 1, 1)).days


START, MID, END = map(_jan1, (1995, 1996, 1997))
PRIORITIES = ["1-URGENT", "2-HIGH", "3-MEDIUM", "4-NOT SPECIFIED", "5-LOW"]
# These collide if the join assumes dbgen's unused bits 3 and 4 are always zero.
FIRST, SECOND = 600_000_001, 600_000_009


def _write_orders(root, first, second):
    _write(root / "customer.parquet", pa.table({
        "c_custkey": [1, 2], "c_nationkey": [1, 2], "c_name": ["C1", "C2"],
    }))
    _write(root / "orders.parquet", pa.table({
        "o_orderkey": [first, second],
        "o_custkey": [1, 2],
        "o_orderdate": [date(1995, 1, 1), date(1996, 1, 1)],
        "o_orderpriority": ["1-URGENT", "3-MEDIUM"],
        "o_orderstatus": ["F", "O"],
        "o_totalprice": _dec([40, 40]),
    }), use_dictionary=["o_orderdate", "o_orderpriority", "o_orderstatus"])
    # Only supplier 1 is late on each order. Only the first order is final.
    _write(root / "lineitem.parquet", pa.table({
        "l_orderkey": [first, first, second, second],
        "l_suppkey": [1, 2, 1, 2],
        "l_partkey": [1] * 4,
        "l_quantity": _dec([20, 15, 2, 3]),
        "l_extendedprice": _dec([10, 30, 20, 20]),
        "l_discount": _dec([0] * 4),
        "l_shipmode": ["MAIL", "MAIL", "SHIP", "SHIP"],
        "l_shipdate": [date(1995, 2, 1)] * 2 + [date(1996, 2, 1)] * 2,
        "l_commitdate": [date(1995, 2, 2)] * 2 + [date(1996, 2, 2)] * 2,
        "l_receiptdate": [date(y, 2, d) for y in (1995, 1996) for d in (3, 2)],
    }), row_group_size=1, use_dictionary=False)


class LargeOrderKeyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ctx = ma.get_context()
        if not ctx.metal or not hasattr(_plugin(ctx.lib), "metal_arrow_tpch_q04"):
            raise unittest.SkipTest("requires the Metal TPC-H fused routes")
        cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        _write_orders(cls.root, FIRST, SECOND)
        _write(cls.root / "region.parquet", pa.table({"r_regionkey": [0], "r_name": ["EUROPE"]}))
        _write(cls.root / "nation.parquet", pa.table({
            "n_nationkey": [1, 2], "n_regionkey": [0, 0], "n_name": ["FRANCE", "GERMANY"],
        }))
        _write(cls.root / "supplier.parquet", pa.table({
            "s_suppkey": [1, 2], "s_nationkey": [1, 2], "s_name": ["S1", "S2"],
        }))
        _write(cls.root / "part.parquet", pa.table({
            "p_partkey": [1], "p_name": ["dark green"], "p_type": ["ECONOMY ANODIZED STEEL"],
        }))
        _write(cls.root / "partsupp.parquet", pa.table({
            "ps_partkey": [1, 1], "ps_suppkey": [1, 2], "ps_supplycost": _dec([1, 1]),
        }), use_dictionary=False)

    def assert_fused(self, result, **expected):
        self.assertIsNotNone(result, "unexpected fallback to the general plan")
        self.assertEqual(result.to_pydict(), expected)

    def test_q04(self):
        result = tf.try_tpch_q04(self.root, START, END, PRIORITIES)
        self.assert_fused(result, o_orderpriority=["1-URGENT", "3-MEDIUM"], order_count=[1, 1])

    def test_q05(self):
        result = tf.try_tpch_q05(self.root, "EUROPE", START, END)
        self.assert_fused(result, n_name=["GERMANY", "FRANCE"], revenue=[200_000, 100_000])

    def test_q07(self):
        result = tf.try_tpch_q07(self.root, "FRANCE", "GERMANY", START, MID, END, 1995, 1996)
        self.assert_fused(result, supp_nation=["FRANCE", "GERMANY"], cust_nation=["GERMANY", "FRANCE"],
                          l_year=[1996, 1995], revenue=[200_000, 300_000])

    def test_q08(self):
        result = tf.try_tpch_q08(self.root, "EUROPE", "FRANCE", "ECONOMY ANODIZED STEEL",
                                 START, MID, END, 1995, 1996)
        self.assert_fused(result, o_year=[1995, 1996], mkt_share=[0.25, 0.5])

    def test_q09(self):
        result = tf.try_tpch_q09(self.root, "green")
        # Revenue and profit are returned in units of 0.0001.
        self.assert_fused(result, nation=["FRANCE", "FRANCE", "GERMANY", "GERMANY"],
                          o_year=[1996, 1995, 1996, 1995], sum_profit=[180_000, -100_000, 170_000, 150_000])

    def test_q09_declines_oversized_supplier_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            shutil.copytree(self.root, root)
            _write(root / "supplier.parquet", pa.table({
                "s_suppkey": list(range(1, 10)), "s_nationkey": [1] * 9,
            }))
            _write(root / "partsupp.parquet", pa.table({
                "ps_partkey": [1] * 9, "ps_suppkey": list(range(1, 10)), "ps_supplycost": _dec([1] * 9),
            }), use_dictionary=False)
            self.assertIsNone(tf.try_tpch_q09(root, "green"))

    def test_q12(self):
        result = tf.try_tpch_q12(self.root, "MAIL", "SHIP", START, END)
        self.assert_fused(result, l_shipmode=["MAIL", "SHIP"], high_line_count=[1, 0], low_line_count=[0, 1])

    def test_q18(self):
        result = tf.try_tpch_q18(self.root, 30)
        self.assert_fused(result, c_name=["C1"], o_custkey=[1], o_orderkey=[FIRST],
                          o_orderdate=[START], o_totalprice=[4000], quantity=[3500])

    def test_q21(self):
        self.assert_fused(tf.try_tpch_q21(self.root, "FRANCE"), s_name=["S1"], numwait=[1])

    def test_uint32_max_order_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            last = (1 << 32) - 1
            # Inclusive endpoints need two bitmap words for 33 key positions.
            _write_orders(root, last - 32, last)
            result = tf.try_tpch_q04(root, MID, END, PRIORITIES)
            self.assert_fused(result, o_orderpriority=["3-MEDIUM"], order_count=[1])
            result = tf.try_tpch_q18(root, 4)
            self.assert_fused(result, c_name=["C1", "C2"], o_custkey=[1, 2], o_orderkey=[last - 32, last],
                              o_orderdate=[START, MID], o_totalprice=[4000, 4000], quantity=[3500, 500])

    def test_order_keys_wider_than_uint32_decline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_orders(root, 1, (1 << 32) + 1)
            self.assertIsNone(tf.try_tpch_q04(root, START, END, PRIORITIES))
            self.assertIsNone(tf.try_tpch_q18(root, 30))

    def test_decimals_instead_of_integers(self):
        """Decimals with places after the point are stored as larger integers than their values."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_orders(root, 1, 2)
            for scale in (0, 2):
                keys = pa.array([1, 2]).cast(pa.decimal128(19, 0)).cast(pa.decimal128(12, scale))
                _write(root / "customer.parquet", pa.table({"c_custkey": keys, "c_name": ["C1", "C2"]}))
                orders = pq.read_table(root / "orders.parquet")
                _write(root / "orders.parquet", orders.set_column(1, "o_custkey", keys))
                result = tf.try_tpch_q18(root, 30)
                self.assertEqual(result and result["o_custkey"].to_pylist(), None if scale else [1])

            _write(root / "supplier.parquet", pa.table({"s_suppkey": [1], "s_comment": [""]}))
            _write(root / "partsupp.parquet", pa.table({"ps_partkey": [1], "ps_suppkey": [1]}))
            for scale in (0, 1):
                size = pa.array([14]).cast(pa.decimal128(19, 0)).cast(pa.decimal128(5, scale))
                _write(root / "part.parquet", pa.table({
                    "p_partkey": [1], "p_brand": ["Brand#12"], "p_type": ["LARGE BURNISHED TIN"], "p_size": size,
                }))
                result = tf.try_tpch_q16(root, "Brand#45", "MEDIUM POLISHED", [49, 14], "Customer", "Complaints")
                self.assertEqual(result and result["p_size"].to_pylist(), None if scale else [14])

    def test_unsigned_keys_from_2_63_on_decline(self):
        """Parquet stores them as negative numbers, but the plans must not take them for such."""
        high = 1 << 63
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_orders(root, 1, 2)
            for customer in (1, high + 1):
                keys = pa.array([customer, 2], pa.uint64())
                _write(root / "customer.parquet", pa.table({"c_custkey": keys, "c_name": ["C1", "C2"]}))
                orders = pq.read_table(root / "orders.parquet")
                _write(root / "orders.parquet", orders.set_column(1, "o_custkey", keys))
                result = tf.try_tpch_q18(root, 30)
                self.assertEqual(result and result["o_custkey"].to_pylist(), [1] if customer == 1 else None)

            # The supplier with the highest revenue.
            _write(root / "lineitem.parquet", pa.table({
                "l_suppkey": pa.array([1, high + 3], pa.uint64()), "l_shipdate": [date(1995, 1, 1)] * 2,
                "l_extendedprice": _dec([10, 20]), "l_discount": _dec([0, 0]),
            }), use_dictionary=["l_shipdate", "l_discount"])
            _write(root / "supplier.parquet", pa.table({
                "s_suppkey": pa.array([1, high + 3], pa.uint64()), "s_name": ["S1", "S2"], "s_address": ["", ""],
                "s_phone": ["", ""], "s_comment": ["", ""],
            }))
            self.assertIsNone(tf.try_tpch_q15(root, START, END))

            # No part has the wanted size, so nothing depends on the keys of partsupp.
            _write(root / "supplier.parquet", pa.table({"s_suppkey": [1], "s_comment": [""]}))
            _write(root / "partsupp.parquet", pa.table({"ps_partkey": [1, 10**12], "ps_suppkey": [1, 1]}))
            for part in (2, high + 5):
                _write(root / "part.parquet", pa.table({
                    "p_partkey": pa.array([1, part], pa.uint64()), "p_brand": ["Brand#12"] * 2,
                    "p_type": ["LARGE BURNISHED TIN"] * 2, "p_size": [50] * 2,
                }))
                result = tf.try_tpch_q16(root, "Brand#45", "MEDIUM POLISHED", [49, 14], "Customer", "Complaints")
                self.assertEqual(None if result is None else result.num_rows, 0 if part == 2 else None)


if __name__ == "__main__":
    unittest.main()
