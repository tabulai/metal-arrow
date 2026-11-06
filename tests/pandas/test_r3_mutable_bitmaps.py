"""Strict routing follows pandas when Arrow's cached null count has gone stale."""

import unittest

import numpy as np
import pandas as pd
import pyarrow as pa

import metal_arrow.pandas as mp
from metal_arrow.pandas import _routing
from r4_pilot_test_support import staged_pilot


def mutable_int64(values, bits):
    validity = bytearray([bits])
    data = np.array(values, dtype=np.int64)
    array = pa.Array.from_buffers(pa.int64(), len(data),
                                  [pa.py_buffer(validity), pa.py_buffer(data)], null_count=-1)
    column = pd.arrays.ArrowExtensionArray(array)
    assert column._pa_array.null_count == len(data) - bits.bit_count()
    return validity, column


def integers(values):
    return pd.array(values, dtype="int64[pyarrow]")


class MutableBitmapTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(staged_pilot())
        # The original public call may invoke the legacy take hook during
        # pandas result assembly. It must also handle the stale bitmap.
        mp.enable(operations=_routing.OPERATIONS, min_rows=0, strict=True)
        if any(mp.status()["relational_hooks"].get(op) != "installed" for op in _routing.RELATIONAL):
            self.skipTest("requires all three qualified pandas hooks")

    def compare(self, op, make, changed_bits):
        bits, call = make()
        mp.reset_stats()
        call()
        self.assertEqual(mp.status()["calls"][op]["native"], 1)
        bits[0] = changed_bits
        # Create the stock input independently. Both arrays have the same
        # prior cached null count, and both see the same new physical bits.
        stock_bits, stock_call = make()
        stock_bits[0] = changed_bits
        with mp.disabled():
            expected = stock_call()
        mp.reset_stats()
        actual = call()
        if isinstance(expected, pd.Series):
            pd.testing.assert_series_equal(actual, expected, check_exact=True)
        else:
            pd.testing.assert_frame_equal(actual, expected, check_exact=True)
        self.assertEqual(mp.status()["calls"][op].get("native", 0), 0)
        return actual

    def test_filter_payload_and_nested_take(self):
        def make():
            bits, values = mutable_int64([10, 20, 30, 40], 0b1111)
            frame = pd.DataFrame({"v": values}, copy=False)
            mask = pd.Series(pd.array([True, True, False, True], dtype="bool[pyarrow]"))
            return bits, lambda: frame[mask]

        result = self.compare("frame_filter", make, 0b0111)
        self.assertEqual(result["v"].tolist(), [10, 20, 40])

    def test_merge_right_key_becomes_repeated_null(self):
        def make():
            bits, keys = mutable_int64([1, 2, 3, 4], 0b1111)
            left = pd.DataFrame({"k": integers([4, None, 1, None])})
            right = pd.DataFrame({"k": keys, "pos": integers([0, 1, 2, 3])}, copy=False)
            return bits, lambda: left.merge(right, on="k", how="left", sort=False)

        result = self.compare("left_join", make, 0b0011)
        self.assertEqual(result["pos"].tolist(), [pd.NA, 2, 3, 0, 2, 3])

    def test_group_keys_and_values_follow_separate_pandas_rules(self):
        for column, expected in [("k", {1: 10, 2: 20, 3: 30}),
                                 ("v", {1: 10, 2: 20, 3: 30, 4: 40})]:
            with self.subTest(column=column):
                def make():
                    data = {"k": [1, 2, 3, 4], "v": [10, 20, 30, 40]}
                    bits, payload = mutable_int64(data[column], 0b1111)
                    frame = pd.DataFrame({name: payload if name == column else integers(values)
                                          for name, values in data.items()}, copy=False)
                    return bits, lambda: frame.groupby("k", sort=False)["v"].sum()

                self.assertEqual(self.compare("group_sum", make, 0b0111).to_dict(), expected)


if __name__ == "__main__":
    unittest.main()
