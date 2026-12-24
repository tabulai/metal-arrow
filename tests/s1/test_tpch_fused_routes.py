"""Unit tests for fused Parquet-to-Metal TPC-H routes, merged kernels, and MA_ENOTSUP fallbacks."""

from collections import Counter
from datetime import date
from decimal import Decimal
from pathlib import Path
import random
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

import metal_arrow as ma
from metal_arrow import _tpch_fused as tf
from metal_arrow.parquet import _plugin
from tpch_tables import SINGLE_PAGES


def _dec(values, precision=15, scale=2):
    return pa.array([Decimal(str(v)) for v in values], pa.decimal128(precision, scale))


def _write(path, table, *, compression="zstd", row_group_size=None, use_dictionary=True):
    pq.write_table(
        table,
        path,
        compression=compression,
        row_group_size=row_group_size,
        use_dictionary=use_dictionary,
        store_decimal_as_integer=True,
        **SINGLE_PAGES,
    )


class TpchFusedRoutesTests(unittest.TestCase):
    def setUp(self):
        ctx = ma.get_context()
        if not ctx.metal or not hasattr(_plugin(ctx.lib), "metal_arrow_tpch_q13"):
            self.skipTest("requires the Metal TPC-H fused routes")
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)

    def test_q04_merged_pipeline_and_duplicate_key_fallback(self):
        start = (date(1993, 7, 1) - date(1970, 1, 1)).days
        end = (date(1993, 10, 1) - date(1970, 1, 1)).days
        orders = pa.table({
            "o_orderkey": pa.array([1, 2, 3, 4, 5], pa.int64()),
            "o_orderdate": pa.array(
                [date(1993, 7, 1), date(1993, 8, 15), date(1993, 9, 30), date(1993, 10, 1), date(1993, 7, 10)],
                pa.date32(),
            ),
            "o_orderpriority": pa.array(["1-URGENT", "2-HIGH", "1-URGENT", "1-URGENT", "3-MEDIUM"]),
        })
        lineitem = pa.table({
            "l_orderkey": pa.array([1, 1, 2, 3, 4, 5], pa.int64()),
            "l_commitdate": pa.array(
                [date(1993, 8, 1), date(1993, 8, 2), date(1993, 9, 1), date(1993, 10, 1), date(1993, 10, 1), date(1993, 8, 1)],
                pa.date32(),
            ),
            "l_receiptdate": pa.array(
                [date(1993, 8, 5), date(1993, 8, 6), date(1993, 9, 1), date(1993, 10, 2), date(1993, 10, 9), date(1993, 8, 3)],
                pa.date32(),
            ),
        })
        _write(self.root / "orders.parquet", orders, row_group_size=2)
        _write(self.root / "lineitem.parquet", lineitem, row_group_size=2)
        prios = ["1-URGENT", "2-HIGH", "3-MEDIUM", "4-NOT SPECIFIED", "5-LOW"]
        before = ma.get_context().counters()
        res = tf.try_tpch_q04(self.root, start, end, prios)
        after = ma.get_context().counters()
        self.assertIsNotNone(res)
        self.assertGreaterEqual(after["gpu_dispatches"] - before["gpu_dispatches"], 1)
        self.assertEqual(res.to_pydict(), {"o_orderpriority": ["1-URGENT", "3-MEDIUM"], "order_count": [2, 1]})

        # Duplicate o_orderkey with distinct priorities is handled accurately by ma_q04_count_prio_direct!
        dup_orders = pa.table({
            "o_orderkey": pa.array([1, 1], pa.int64()),
            "o_orderdate": pa.array([date(1993, 7, 1), date(1993, 7, 2)], pa.date32()),
            "o_orderpriority": pa.array(["1-URGENT", "2-HIGH"]),
        })
        _write(self.root / "orders.parquet", dup_orders)
        dup_res = tf.try_tpch_q04(self.root, start, end, prios)
        self.assertIsNotNone(dup_res)
        self.assertEqual(dup_res.to_pydict(), {"o_orderpriority": ["1-URGENT", "2-HIGH"], "order_count": [1, 1]})

        # Non-positive o_orderkey outside dense domain must cleanly decline (MA_ENOTSUP -> None).
        bad_orders = pa.table({
            "o_orderkey": pa.array([-5, 1], pa.int64()),
            "o_orderdate": pa.array([date(1993, 7, 1), date(1993, 7, 2)], pa.date32()),
            "o_orderpriority": pa.array(["1-URGENT", "2-HIGH"]),
        })
        _write(self.root / "orders.parquet", bad_orders)
        self.assertIsNone(tf.try_tpch_q04(self.root, start, end, prios))

    def test_q11_decimal128_export_and_empty_nation_fallback(self):
        _write(self.root / "nation.parquet", pa.table({
            "n_nationkey": pa.array([1, 2], pa.int64()),
            "n_name": pa.array(["GERMANY", "FRANCE"]),
            "n_regionkey": pa.array([0, 0], pa.int64()),
        }))
        _write(self.root / "supplier.parquet", pa.table({
            "s_suppkey": pa.array([10, 20, 30], pa.int64()),
            "s_nationkey": pa.array([1, 2, 1], pa.int64()),
        }), row_group_size=2)
        _write(self.root / "partsupp.parquet", pa.table({
            "ps_partkey": pa.array([100, 100, 200, 300], pa.int64()),
            "ps_suppkey": pa.array([10, 30, 10, 20], pa.int64()),
            "ps_availqty": pa.array([10, 5, 2, 100], pa.int32()),
            "ps_supplycost": _dec(["10.00", "20.00", "5.00", "99.00"]),
        }), row_group_size=2, use_dictionary=["ps_availqty"])

        # German total = 10*10 + 5*20 + 2*5 = 210.00; threshold 210 / 2 = 105.00 -> only part 100 (200.00).
        res = tf.try_tpch_q11(self.root, "GERMANY", 2)
        self.assertIsNotNone(res)
        self.assertEqual(res.schema.field("value").type, pa.decimal128(38, 2))
        self.assertEqual(res.to_pydict(), {"ps_partkey": [100], "value": [Decimal("200.00")]})

        # Unknown nation declines cleanly to general plan.
        self.assertIsNone(tf.try_tpch_q11(self.root, "ATLANTIS", 2))

    def test_q13_short_words_long_comments_and_duplicate_customers(self):
        n_cust = 120
        n_ord = 1800
        comments = []
        o_ck = []
        for i in range(n_ord):
            ck = (i % 100) + 1  # customers 101..120 have 0 orders
            o_ck.append(ck)
            if i % 19 == 0:
                comments.append(f"order {i:04d} has special filler text and requests at end {i:04d}")
            elif i % 13 == 0:
                comments.append(f"order {i:04d} has requests before special so it must NOT be excluded")
            else:
                comments.append(f"ordinary comment payload padding text row number {i:04d} ok")
        _write(self.root / "customer.parquet", pa.table({"c_custkey": pa.array(range(1, n_cust + 1), pa.int64())}),
               row_group_size=60, use_dictionary=False)
        _write(self.root / "orders.parquet", pa.table({
            "o_custkey": pa.array(o_ck, pa.int64()),
            "o_comment": pa.array(comments),
        }), row_group_size=900, use_dictionary=False)

        counts = Counter()
        for ck, cmt in zip(o_ck, comments, strict=True):
            p1 = cmt.find("special")
            excl = p1 >= 0 and cmt.find("requests", p1 + len("special")) >= 0
            if not excl:
                counts[ck] += 1
        hist = Counter(counts.get(ck, 0) for ck in range(1, n_cust + 1))
        expected = sorted(((cnt, c) for c, cnt in hist.items()), reverse=True)

        before = ma.get_context().counters()
        res = tf.try_tpch_q13(self.root, "special", "requests")
        after = ma.get_context().counters()
        self.assertIsNotNone(res)
        self.assertGreaterEqual(after["gpu_dispatches"] - before["gpu_dispatches"], 1)
        got = [(r["custdist"], r["c_count"]) for r in res.to_pylist()]
        self.assertEqual(got, expected)

        # Words of less than 4 characters
        res_short = tf.try_tpch_q13(self.root, "ok", "zz")
        self.assertIsNotNone(res_short)
        self.assertEqual(sum(r["custdist"] for r in res_short.to_pylist()), n_cust)

        # A comment that is much longer than the others
        big_comments = ["x" * 5000 if i == 5 else comments[i] for i in range(50)]
        _write(self.root / "orders.parquet", pa.table({
            "o_custkey": pa.array(o_ck[:50], pa.int64()),
            "o_comment": pa.array(big_comments),
        }), use_dictionary=False)
        res_big = tf.try_tpch_q13(self.root, "special", "requests")
        self.assertIsNotNone(res_big)
        self.assertEqual(sum(r["custdist"] for r in res_big.to_pylist()), n_cust)

        # Duplicate customer key must cleanly decline (MA_ENOTSUP -> None).
        _write(self.root / "customer.parquet", pa.table({"c_custkey": pa.array([1, 1, 2], pa.int64())}))
        self.assertIsNone(tf.try_tpch_q13(self.root, "special", "requests"))

    def test_q13_exclusions_in_last_row_groups(self):
        # A short initial group is a poor proxy for the later decode cost.
        # All workers used to yield the final groups to one another.
        n = 4096
        ids = pa.array(range(1, n + 1), pa.int64())
        _write(self.root / "customer.parquet", pa.table({"c_custkey": ids}), use_dictionary=False)

        def group(comment):
            return pa.table({"o_custkey": ids, "o_comment": [comment] * n})

        small = group("ordinary")
        large = group("a" * 192)
        excluded = group("special requests" + "z" * 176)
        with pq.ParquetWriter(
            self.root / "orders.parquet", small.schema, use_dictionary=False, compression="zstd",
            data_page_version="1.0", data_page_size=1 << 20, write_statistics=False,
        ) as writer:
            for table, groups in ((small, 24), (large, 92), (excluded, 12)):
                for _ in range(groups):
                    writer.write_table(table)

        result = tf.try_tpch_q13(self.root, "special", "requests")
        self.assertIsNotNone(result)
        self.assertEqual(result.to_pydict(), {"c_count": [116], "custdist": [n]})

    def test_q16_dict_labels_gpu_compact_and_dedup(self):
        _write(self.root / "part.parquet", pa.table({
            "p_partkey": pa.array([1, 2, 3, 4], pa.int64()),
            "p_brand": pa.array(["Brand#11", "Brand#45", "Brand#11", "Brand#22"]),
            "p_type": pa.array(["STANDARD POLISHED", "STANDARD POLISHED", "MEDIUM POLISHED", "SMALL BRUSHED"]),
            "p_size": pa.array([3, 3, 3, 9], pa.int32()),
        }), row_group_size=2, use_dictionary=True)
        _write(self.root / "supplier.parquet", pa.table({
            "s_suppkey": pa.array([10, 20, 30], pa.int64()),
            "s_comment": pa.array(["good", "Customer had Complaints", "reliable"]),
        }), use_dictionary=False)
        _write(self.root / "partsupp.parquet", pa.table({
            "ps_partkey": pa.array([1, 1, 1, 2, 3, 4, 4], pa.int64()),
            "ps_suppkey": pa.array([10, 20, 30, 10, 10, 10, 10], pa.int64()),
        }), row_group_size=3, use_dictionary=False)
        res = tf.try_tpch_q16(self.root, "Brand#45", "MEDIUM POLISHED", [3, 9], "Customer", "Complaints")
        self.assertIsNotNone(res)
        self.assertEqual(res.to_pydict(), {
            "p_brand": ["Brand#11", "Brand#22"],
            "p_type": ["STANDARD POLISHED", "SMALL BRUSHED"],
            "p_size": [3, 9],
            "supplier_cnt": [2, 1],
        })

    def test_q16_labels_differ_between_row_groups(self):
        rng = random.Random(16)
        parts = [(key, f"Brand#{key // 50 + rng.randrange(5)}",
                  f"{rng.choice(['SMALL', 'LARGE'])} {key // 100 + rng.randrange(4)}", rng.choice([3, 9]))
                 for key in range(1, 1001)]
        offers = [(key, rng.randrange(1, 30)) for key in range(1, 1001) for _ in range(4)]
        _write(self.root / "part.parquet", pa.table({
            "p_partkey": [p[0] for p in parts], "p_brand": [p[1] for p in parts], "p_type": [p[2] for p in parts],
            "p_size": pa.array([p[3] for p in parts], pa.int32()),
        }), row_group_size=25)
        _write(self.root / "supplier.parquet", pa.table({
            "s_suppkey": range(1, 30),
            "s_comment": ["Customer Complaints" if key == 5 else "good" for key in range(1, 30)],
        }), use_dictionary=False)
        _write(self.root / "partsupp.parquet", pa.table({
            "ps_partkey": [key for key, _ in offers], "ps_suppkey": [supplier for _, supplier in offers],
        }), row_group_size=500, use_dictionary=False)
        suppliers = {}
        for key, supplier in offers:
            _, brand, kind, size = parts[key - 1]
            if brand != "Brand#7" and not kind.startswith("LARGE 1") and supplier != 5:
                suppliers.setdefault((brand, kind, size), set()).add(supplier)
        expected = sorted((-len(found), *part) for part, found in suppliers.items())
        res = tf.try_tpch_q16(self.root, "Brand#7", "LARGE 1", [3, 9], "Customer", "Complaints")
        self.assertIsNotNone(res)
        self.assertEqual([(-r["supplier_cnt"], r["p_brand"], r["p_type"], r["p_size"]) for r in res.to_pylist()], expected)

    def test_q18_sorted_run_sum_and_unsorted_rejection(self):
        _write(self.root / "customer.parquet", pa.table({
            "c_custkey": pa.array([1, 2], pa.int64()),
            "c_name": pa.array(["Customer#1", "Customer#2"]),
        }))
        _write(self.root / "orders.parquet", pa.table({
            "o_orderkey": pa.array([10, 20], pa.int64()),
            "o_custkey": pa.array([1, 2], pa.int64()),
            "o_orderdate": pa.array([date(1995, 1, 1), date(1995, 2, 1)], pa.date32()),
            "o_totalprice": _dec(["100.50", "250.00"]),
        }), use_dictionary=["o_orderdate"])
        # Order 10 spans row groups (200 + 150 = 350 > 300); order 20 = 100 <= 300.
        _write(self.root / "lineitem.parquet", pa.table({
            "l_orderkey": pa.array([10, 10, 20], pa.int64()),
            "l_quantity": _dec(["200.00", "150.00", "100.00"]),
        }), row_group_size=1, use_dictionary=False)

        res = tf.try_tpch_q18(self.root, 300)
        self.assertIsNotNone(res)
        self.assertEqual(res.to_pydict()["o_orderkey"], [10])
        self.assertEqual(res.to_pydict()["quantity"], [35000])

        # Unsorted l_orderkey must cleanly decline (MA_ENOTSUP -> None).
        _write(self.root / "lineitem.parquet", pa.table({
            "l_orderkey": pa.array([20, 10, 20], pa.int64()),
            "l_quantity": _dec(["100.00", "350.00", "100.00"]),
        }), use_dictionary=False)
        self.assertIsNone(tf.try_tpch_q18(self.root, 300))

    def test_q21_sorted_run_and_unsorted_rejection(self):
        _write(self.root / "nation.parquet", pa.table({
            "n_nationkey": pa.array([1, 2], pa.int64()),
            "n_name": pa.array(["SAUDI ARABIA", "GERMANY"]),
            "n_regionkey": pa.array([0, 0], pa.int64()),
        }))
        _write(self.root / "supplier.parquet", pa.table({
            "s_suppkey": pa.array([1, 2], pa.int64()),
            "s_name": pa.array(["Supp#1", "Supp#2"]),
            "s_nationkey": pa.array([1, 2], pa.int64()),
        }))
        _write(self.root / "orders.parquet", pa.table({
            "o_orderkey": pa.array([10, 20], pa.int64()),
            "o_orderstatus": pa.array(["F", "F"]),
        }))
        # Order 10: supp 1 late, supp 2 on-time -> supp 1 qualifies!
        # Order 20: both supp 1 and supp 2 late -> neither qualifies!
        _write(self.root / "lineitem.parquet", pa.table({
            "l_orderkey": pa.array([10, 10, 20, 20], pa.int64()),
            "l_suppkey": pa.array([1, 2, 1, 2], pa.int64()),
            "l_commitdate": pa.array([date(1995, 1, 1)] * 4, pa.date32()),
            "l_receiptdate": pa.array(
                [date(1995, 1, 5), date(1995, 1, 1), date(1995, 1, 5), date(1995, 1, 6)],
                pa.date32(),
            ),
        }), row_group_size=2, use_dictionary=False)

        res = tf.try_tpch_q21(self.root, "SAUDI ARABIA")
        self.assertIsNotNone(res)
        self.assertEqual(res.to_pydict(), {"s_name": ["Supp#1"], "numwait": [1]})

        # Unsorted l_orderkey must cleanly decline.
        _write(self.root / "lineitem.parquet", pa.table({
            "l_orderkey": pa.array([20, 10, 10, 20], pa.int64()),
            "l_suppkey": pa.array([1, 1, 2, 2], pa.int64()),
            "l_commitdate": pa.array([date(1995, 1, 1)] * 4, pa.date32()),
            "l_receiptdate": pa.array(
                [date(1995, 1, 5), date(1995, 1, 5), date(1995, 1, 1), date(1995, 1, 6)],
                pa.date32(),
            ),
        }), use_dictionary=False)
        self.assertIsNone(tf.try_tpch_q21(self.root, "SAUDI ARABIA"))

    def test_q22_country_codes_and_order_exclusion(self):
        _write(self.root / "customer.parquet", pa.table({
            "c_custkey": pa.array([1, 2, 3, 4], pa.int64()),
            "c_phone": pa.array(["13-111", "13-222", "31-333", "99-444"]),
            "c_acctbal": _dec(["10.00", "50.00", "40.00", "100.00"]),
        }), row_group_size=2)
        _write(self.root / "orders.parquet", pa.table({
            "o_custkey": pa.array([2], pa.int64()),
        }))
        res = tf.try_tpch_q22(self.root, ("13", "31", "23", "29", "30", "18", "17"))
        self.assertIsNotNone(res)
        self.assertEqual(res.to_pydict(), {"cntrycode": ["31"], "numcust": [1], "totacctbal": [4000]})

    def test_q22_customers_with_several_orders(self):
        _write(self.root / "customer.parquet", pa.table({
            "c_custkey": [1, 2, 30, 31, 32, 33, 62, 63, 64],
            "c_phone": ["13-111"] * 9,
            "c_acctbal": _dec(["1.00"] + ["10.00"] * 8),
        }))
        # Several lanes find the same customers, whose bits are next to each other and in different words.
        orders = [31, 32, 63, 31] * (16 * 48) + [2, 62, 64, 32] * (16 * 12)
        schema = pa.schema([pa.field("o_custkey", pa.int64(), nullable=False)])
        _write(self.root / "orders.parquet", pa.table({"o_custkey": orders}, schema=schema),
               row_group_size=64, use_dictionary=False)
        result = tf.try_tpch_q22(self.root, ("13", "31", "23", "29", "30", "18", "17"))
        self.assertIsNotNone(result)
        # Only keys 30 and 33 have above-average balances and no orders.
        self.assertEqual(result.to_pydict(), {"cntrycode": ["13"], "numcust": [2], "totacctbal": [2000]})


if __name__ == "__main__":
    unittest.main()
