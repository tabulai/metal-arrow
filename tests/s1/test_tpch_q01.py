"""Q1 result transport for legacy plug-ins and charges beyond signed int64."""

from contextlib import nullcontext
from decimal import Decimal
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pyarrow as pa

from bench.tpch.metal_common import finish
from metal_arrow import _tpch_fused as tf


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
