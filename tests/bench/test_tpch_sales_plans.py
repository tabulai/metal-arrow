"""Cover the general plans when the Q6 and Q13 reductions decline input."""

from datetime import date
from decimal import Decimal
from pathlib import Path
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from bench.tpch.metal_q01_06 import q06
from bench.tpch.metal_q13 import q13


class SalesPlanTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_discount_outside_unsigned_price_domain(self):
        def decimal_column(*values):
            return pa.array([Decimal(v) for v in values], pa.decimal128(15, 2))

        items = pa.table({
            "l_shipdate": [date(1994, 1, 1), date(1994, 12, 31), date(1995, 1, 1)],
            "l_quantity": decimal_column("1", "23", "1"),
            "l_discount": decimal_column("0.05", "0.07", "0.06"),
            "l_extendedprice": decimal_column("-1.23", "3.45", "9.99"),
        })
        pq.write_table(items, self.root / "lineitem.parquet")
        self.assertEqual(q06(self.root, fused=True).to_pydict(), {"revenue": [Decimal("0.1800")]})

    def test_sparse_customers_and_large_counts(self):
        for ids in ([1, 3, 5, 6], [1, 2, 3, 4]):
            with self.subTest(ids=ids):
                customers = pa.table({"c_custkey": ids})
                orders = pa.table({
                    "o_custkey": [ids[0]] * 256 + [ids[1], ids[2]],
                    "o_comment": ["ordinary"] * 256 + ["special requests", "requests special"],
                })
                pq.write_table(customers, self.root / "customer.parquet")
                pq.write_table(orders, self.root / "orders.parquet")
                self.assertEqual(q13(self.root).to_pydict(), {"c_count": [0, 256, 1], "custdist": [2, 1, 1]})
