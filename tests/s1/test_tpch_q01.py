"""Q1 against exact sums, its limits, and its result transport for charges beyond signed int64."""

from contextlib import nullcontext
from decimal import Decimal
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa

from bench.tpch.metal_common import finish
import metal_arrow as ma
from metal_arrow import _tpch_fused as tf
from metal_arrow.parquet import _plugin
from test_tpch_fused_routes import _write

CUTOFF = 10_000  # the last ship date that counts, in days
DECIMALS = ("l_quantity", "l_extendedprice", "l_discount", "l_tax")


class FusedQ01Tests(unittest.TestCase):
    def totals(self, charges, *, wide):
        # Exercise the Python boundary without scanning hundreds of millions of rows.
        def query(handle, root, cutoff, out, capacity):
            width = 16 if wide else 8
            self.assertEqual(capacity, 72 if wide else 36)
            buf = memoryview(out).cast("B")
            for code, charge in charges.items():
                row = (42, 1234, 123400, charge, 0, 1)
                start = code * 6 * width
                buf[start:start + 6 * width] = b"".join(v.to_bytes(width, sys.byteorder) for v in row)
            return tf.f.OK

        plugin = SimpleNamespace()
        if wide:
            plugin.metal_arrow_tpch_q01_wide = query
        else:
            plugin.metal_arrow_tpch_q01 = query
        ctx = SimpleNamespace(metal=True, lib=None, borrow=nullcontext, check=lambda s: self.assertEqual(s, tf.f.OK))
        with (
            patch.object(tf, "get_context", return_value=ctx),
            patch.object(tf, "_plugin", return_value=plugin),
            patch.object(tf, "table", lambda data, context: data),
        ):
            return tf.try_tpch_q01(".", 0)

    def test_wide_charge_is_exact_through_final_scale(self):
        # N/O at SF100 crosses the sign bit. Also exercise a non-zero upper word.
        totals = self.totals({3: 11016932248183655467, 4: (1 << 64) + 7}, wide=True)
        self.assertEqual(totals["code"].to_pylist(), [3, 4])
        self.assertEqual(totals["sum_charge"].type, pa.decimal128(38, 0))
        charges = finish(totals, sum_charge=6)["sum_charge"]
        self.assertEqual(charges.to_pylist(), [Decimal("11016932248183.655467"), Decimal("18446744073709.551623")])

    def test_small_totals_keep_int64_for_both_plugin_versions(self):
        for wide in (False, True):
            with self.subTest(wide=wide):
                totals = self.totals({0: 12340000}, wide=wide)
                self.assertEqual(totals["sum_charge"].type, pa.int64())
                self.assertEqual(totals["sum_charge"].to_pylist(), [12340000])
                self.assertEqual(totals["count_order"].to_pylist(), [1])


def _rows(count, seed, rates=100):
    """Unscaled columns with all six groups. Some rows have the largest values that the plan takes."""
    random = np.random.default_rng(seed)
    largest = random.random(count) < 0.1
    return {
        "l_shipdate": random.integers(CUTOFF - 9, CUTOFF + 4, count),
        "l_returnflag": random.choice(["A", "N", "R"], count),
        "l_linestatus": random.choice(["F", "O"], count),
        "l_quantity": np.where(largest, 255, random.integers(0, 256, count)) * 100,
        "l_extendedprice": np.where(largest, 42_949_672, random.integers(0, 42_949_673, count)),
        "l_discount": np.where(largest, 0, random.integers(0, rates + 1, count)),
        "l_tax": np.where(largest, rates, random.integers(0, rates + 1, count)),
    }


def _table(rows, nullable=True, nulls=()):
    """The columns as DuckDB writes them. `nulls` names columns whose first value is missing."""
    arrays, fields = [], []
    for name, values in rows.items():
        dtype = pa.decimal128(15, 2) if name in DECIMALS else pa.date32() if name == "l_shipdate" else pa.string()
        if name in DECIMALS:
            words = np.stack([values, values >> 63], axis=1)
            array = pa.Array.from_buffers(dtype, len(values), [None, pa.py_buffer(words.tobytes())])
        else:
            array = pa.array(values.astype(np.int32) if name == "l_shipdate" else values, dtype)
        if name in nulls:
            array = pa.concat_arrays([pa.nulls(1, dtype), array[1:]])
        arrays.append(array)
        fields.append(pa.field(name, dtype, nullable))
    return pa.table(arrays, schema=pa.schema(fields))


def _sums(rows):
    """What the plan returns for these rows."""
    out = {name: [] for name in ("code", "sum_qty", "sum_base_price", "sum_disc_price", "sum_charge",
                                 "sum_discount", "count_order")}
    for code in range(6):
        mine = ((rows["l_shipdate"] <= CUTOFF) & (rows["l_returnflag"] == "ANR"[code // 2]) &
                (rows["l_linestatus"] == "FO"[code % 2]))
        if not mine.any():
            continue
        quantity, price, discount, tax = (rows[name][mine] for name in DECIMALS)
        discounted = price * (100 - discount)
        values = (code, quantity.sum() // 100, price.sum(), discounted.sum(), (discounted * (100 + tax)).sum(),
                  discount.sum(), mine.sum())
        for column, value in zip(out.values(), values):
            column.append(int(value))
    return out


class FusedQ01FileTests(unittest.TestCase):
    def setUp(self):
        ctx = ma.get_context()
        if not ctx.metal or not hasattr(_plugin(ctx.lib), "metal_arrow_tpch_q01_wide"):
            self.skipTest("requires the Metal TPC-H fused routes")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def run_q01(self, root=None):
        totals = tf.try_tpch_q01(root or self.root, CUTOFF)
        return None if totals is None else totals.to_pydict()

    def test_sums_are_exact_for_every_layout(self):
        plain_price = [name for name in _rows(1, 0) if name != "l_extendedprice"]
        layouts = (
            dict(use_dictionary=plain_price, row_group_size=1000),
            dict(use_dictionary=plain_price, row_group_size=1000, compression="none"),
            dict(use_dictionary=False, row_group_size=3001),
            dict(use_dictionary=True, row_group_size=70_000),
            dict(use_dictionary=plain_price, row_group_size=130_000),
        )
        for count, rates in ((1, 100), (17, 10), (5000, 10), (150_000, 100)):
            rows = _rows(count, count, rates)
            for layout in layouts:
                for nullable in (False, True):
                    with self.subTest(count=count, nullable=nullable, **layout):
                        _write(self.root / "lineitem.parquet", _table(rows, nullable), **layout)
                        self.assertEqual(self.run_q01(), _sums(rows))

    def test_a_charge_beyond_int64(self):
        count, money = 11_000_000, pa.decimal128(15, 2)
        values = {
            "l_shipdate": pa.scalar(0, pa.date32()), "l_returnflag": "N", "l_linestatus": "O",
            "l_quantity": pa.scalar(Decimal(255), money), "l_extendedprice": pa.scalar(Decimal("429496.72"), money),
            "l_discount": pa.scalar(Decimal(0), money), "l_tax": pa.scalar(Decimal(1), money),
        }
        _write(self.root / "lineitem.parquet", pa.table({k: pa.repeat(v, count) for k, v in values.items()}),
               row_group_size=100_000)
        charge = count * 42_949_672 * 100 * 200
        self.assertGreater(charge, 1 << 63)
        self.assertEqual(self.run_q01(), {
            "code": [3], "sum_qty": [count * 255], "sum_base_price": [count * 42_949_672],
            "sum_disc_price": [count * 42_949_672 * 100], "sum_charge": [Decimal(charge)], "sum_discount": [0],
            "count_order": [count],
        })

    def test_no_row_before_the_cutoff(self):
        rows = _rows(100, 1)
        rows["l_shipdate"] += 100
        _write(self.root / "lineitem.parquet", _table(rows))
        self.assertEqual(self.run_q01(), _sums(rows))

    def test_prices_that_the_gpu_decodes(self):
        # So many row groups are worth a batch on the GPU. Both files need the same buffers, so sums
        # of prices that are not decoded yet would show.
        roots, sums = [], []
        for seed in (1, 2):
            rows = _rows(300 * 700, seed, rates=10)
            roots.append(self.root / str(seed))
            roots[-1].mkdir()
            _write(roots[-1] / "lineitem.parquet", _table(rows, nullable=False), row_group_size=700,
                   use_dictionary=[name for name in rows if name != "l_extendedprice"])
            sums.append(_sums(rows))
        ctx = ma.get_context()
        for repeat in range(10):
            before = ctx.counters()["gpu_operations"]
            self.assertEqual(self.run_q01(roots[repeat % 2]), sums[repeat % 2])
            self.assertEqual(ctx.counters()["gpu_operations"] - before, 2)  # decode, add up

        rows["l_extendedprice"][len(rows["l_tax"]) // 2] = -1
        _write(roots[0] / "lineitem.parquet", _table(rows, nullable=False), row_group_size=700,
               use_dictionary=[name for name in rows if name != "l_extendedprice"])
        self.assertIsNone(self.run_q01(roots[0]))

    def test_other_values_are_left_to_the_general_engine(self):
        rows = _rows(1000, 3)
        cases = [("l_extendedprice", v) for v in (-1, 42_949_673, 1 << 32)]
        cases += [(name, v) for name in ("l_discount", "l_tax") for v in (-1, 101, 256)]
        cases += [("l_quantity", v) for v in (-100, 150, 25_600)]
        cases += [("l_returnflag", v) for v in ("X", "", "AN")] + [("l_linestatus", v) for v in ("P", "", "OF")]
        for use_dictionary in (True, False):
            for name, value in cases:
                with self.subTest(name=name, value=value, use_dictionary=use_dictionary):
                    changed = rows | {name: rows[name].astype(object)}
                    changed[name][500] = value
                    changed[name] = changed[name].astype("U2" if isinstance(value, str) else np.int64)
                    _write(self.root / "lineitem.parquet", _table(changed), use_dictionary=use_dictionary)
                    self.assertIsNone(self.run_q01())
            for name in rows:
                with self.subTest(null=name, use_dictionary=use_dictionary):
                    _write(self.root / "lineitem.parquet", _table(rows, nulls=[name]), use_dictionary=use_dictionary)
                    self.assertIsNone(self.run_q01())
