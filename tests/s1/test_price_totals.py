"""Check the fixed-point GPU reduction against Python integer arithmetic."""

import unittest

import pyarrow as pa

import metal_arrow as ma
from metal_arrow._price_totals import try_discount_total, try_price_totals
from metal_arrow.parquet import _plugin


def sales(rows):
    return ma.table(pa.table({
        name: pa.array(values, type=pa.int32() if i < 3 else pa.int64())
        for i, (name, values) in enumerate(zip(
            ("day", "category", "status", "units", "price", "discount", "tax"), zip(*rows), strict=True
        ))
    }))


def discounts(rows):
    names = ("day", "rate", "units", "price")
    return ma.table(pa.table({
        name: pa.array(values, type=pa.int32() if name == "day" else pa.int64())
        for name, values in zip(names, zip(*rows), strict=True)
    }))


class DiscountTotalTests(unittest.TestCase):
    def setUp(self):
        ctx = ma.get_context()
        if not ctx.metal or not hasattr(_plugin(ctx.lib), "metal_arrow_discount_total"):
            self.skipTest("requires the Metal discount reduction")

    def test_limits_and_partial_group(self):
        rows = [(i % 9 - 5, 4 + i % 5, 22 + i % 4, 1234567 + i) for i in range(10001)]
        rows += [(0, 5, -1, 42), (-3, 7, 23, 123), (1, 6, 23, 1), (0, 5, 24, 1)]
        expected = sum(p * r for d, r, q, p in rows if -3 <= d < 1 and 5 <= r <= 7 and q < 24)
        items = discounts(rows)
        before = items.context.counters()
        result = try_discount_total(items, -3, 1, 5, 7, 24)
        after = items.context.counters()
        self.assertEqual(result.to_pydict(), {"revenue": [expected]})
        for name in ("gpu_operations", "gpu_dispatches"):
            self.assertEqual(after[name] - before[name], 1)

    def test_null_sum_and_zero_sum(self):
        items = discounts([(0, 0, 1, 123), (0, 2**32 + 1, 1, 456), (0, 1, 2**32 + 1, 789)])
        self.assertEqual(try_discount_total(items, 0, 1, 1, 2, 24).to_pydict(), {"revenue": [None]})
        self.assertEqual(try_discount_total(items, 0, 1, 0, 2, 24).to_pydict(), {"revenue": [0]})

    def test_exact_wide_sum_and_overflow(self):
        price = 2**32 - 1
        rate = 2**16 - 1
        row = (0, rate, 1, price)
        result = try_discount_total(discounts([row] * 32768), 0, 1, 1, rate, 2)
        self.assertEqual(result.to_pydict(), {"revenue": [32768 * price * rate]})
        with self.assertRaises(ma.NativeError):
            try_discount_total(discounts([row] * 32769), 0, 1, 1, rate, 2)

    def test_declines_unsupported_inputs(self):
        for price in (-1, 2**32, None):
            self.assertIsNone(try_discount_total(discounts([(0, 1, 1, price)]), 0, 1, 1, 2, 24))
        items = discounts([(0, 1, 1, 42)])
        for bounds in [(0, 1, -1, 1, 24), (0, 1, 1, 65536, 24), (0, 2**31, 1, 1, 24)]:
            self.assertIsNone(try_discount_total(items, *bounds))


class PriceTotalsTests(unittest.TestCase):
    def setUp(self):
        ctx = ma.get_context()
        if not ctx.metal or not hasattr(_plugin(ctx.lib), "metal_arrow_price_totals"):
            self.skipTest("requires the Metal price reduction")

    def test_all_categories_and_partial_tile(self):
        rows = [(i % 7 - 5, i % 3, i % 2, 1 + i % 50, 175000 + i, i % 101, i % 17)
                for i in range(17007)]
        expected = [[0] * 6 for _ in range(6)]
        for day, a, b, units, price, discount, tax in rows:
            if day <= -2:
                net = price * (100 - discount)
                gross = net * (100 + tax)
                sums = expected[a * 2 + b]
                for i, value in enumerate((units, price, net, gross, discount, 1)):
                    sums[i] += value
        items = sales(rows)
        before = items.context.counters()
        result = try_price_totals(items, -2).to_arrow()
        after = items.context.counters()
        for counter in ("gpu_operations", "gpu_dispatches"):
            self.assertEqual(after[counter] - before[counter], 1, counter)
        self.assertEqual([list(row.values()) for row in result.to_pylist()],
                         [[code, *sums] for code, sums in enumerate(expected)])

    def test_wide_simd_sums_and_empty_selection(self):
        # All lanes feed one code. Price and discounted price both need
        # more than 32 bits even before merging SIMD groups.
        n = 8192
        row = (-1, 2, 1, 4194303, 42949672, 0, 100)
        items = sales([row] * n)
        total = try_price_totals(items, -1).to_arrow().to_pylist()[0]
        self.assertEqual(list(total.values()), [5, 4194303*n, 42949672*n, 42949672*100*n,
                                                42949672*20000*n, 0, n])
        self.assertEqual(try_price_totals(items, -2).num_rows, 0)

    def test_unsupported_values_decline_without_wrapping(self):
        for index, value in [(1, 3), (2, 2), (3, -1), (4, 42949673), (5, 101), (6, None)]:
            row = [0, 1, 0, 5, 1234, 10, 5]
            row[index] = value
            with self.subTest(index=index):
                self.assertIsNone(try_price_totals(sales([row]), 0))
