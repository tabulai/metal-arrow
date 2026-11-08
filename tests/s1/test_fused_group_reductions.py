"""Mixed reductions must reproduce the existing binary64 block tree bit for bit."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
import metal_arrow as ma


class FusedGroupReductions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = ma.get_context()
        if not cls.ctx.metal or not hasattr(cls.ctx.lib, "ma_group_reduce_i32x2_f64"):
            raise unittest.SkipTest("requires fused GPU reductions")

    plan = {"sum_x": ("x", "sum"), "mean_b": ("b", "mean"), "sum_a": ("a", "sum"),
            "mean_x": ("x", "mean"), "n": ("x", "size")}

    def compare(self, frame, *, expect_fused=True):
        cpu = ma.group_aggregate(frame, "k", self.plan, execution="cpu")
        before = self.ctx.counters()
        gpu = ma.group_aggregate(frame, "k", self.plan, execution="gpu", output="pandas")
        after = self.ctx.counters()
        self.assertTrue(isinstance(gpu.index, pd.RangeIndex))
        self.assertEqual(gpu.columns.tolist(), cpu.column_names)
        if expect_fused:
            self.assertEqual(after["gpu_operations"] - before["gpu_operations"], 1)
        for k in cpu.column_names:
            left, right = cpu[k].to_numpy(), gpu[k].to_numpy()
            self.assertEqual(left.dtype, right.dtype)
            if left.dtype == np.float64:
                left, right = left.view(np.uint64), right.view(np.uint64)
            np.testing.assert_array_equal(left, right)
        return gpu

    def test_stable_tree_cancellation_and_sparse_keys(self):
        # More than 64/128 positions per observed key, plus many input slices.
        # Consecutive additions of 1 can disappear beside 2**54. A reduction
        # that changes the position of a block boundary will differ in bits.
        for card in (23, 513, 9001):
            rng = np.random.default_rng(card)
            keys = np.array([0, 1, 2, 7, 19, card-1], dtype=np.int32)
            codes = rng.choice(keys, size=420_001)
            x = rng.choice(np.array([2.**54, -2.**54, 1., 2.**-1022, -0., 0.25]), size=len(codes))
            x[codes == 0] = -0.
            x[codes == 1] = np.nextafter(0., 1.)
            x[codes == 7] = np.where(np.arange(len(x))[codes == 7] % 2, np.inf, -np.inf)
            frame = pd.DataFrame({"k": codes, "a": rng.choice(np.array([-2**31, 2**31-1], np.int32), len(x)),
                                  "b": rng.integers(-2**31, 2**31, len(x), dtype=np.int32), "x": x})
            self.compare(frame)

    def test_check_full_domain_after_prefix(self):
        n = 5000
        df = pd.DataFrame({"k": np.zeros(n, dtype=np.int32), "a": np.full(n, -7, np.int32),
                           "b": np.full(n, 3, np.int32), "x": np.full(n, -0., dtype=np.float64)})
        df.loc[2048:2055, "k"] = 513
        self.compare(df)
        for invalid_for_dense in (-12, 2**26):
            df.loc[n-1, "k"] = invalid_for_dense
            self.compare(df, expect_fused=False)

    def test_cpu_float_finisher_uses_detached_pandas_snapshots(self):
        from metal_arrow import _aggregate

        rows = 8193
        keys = np.arange(rows, dtype=np.int32) % 23
        a = np.full(rows, -7, dtype=np.int32)
        b = np.full(rows, 3, dtype=np.int32)
        x = np.arange(rows, dtype=np.float64) / 8
        frame = pd.DataFrame({"k": keys, "a": a, "b": b, "x": x}, copy=False)
        for name, original in (("k", keys), ("a", a), ("b", b), ("x", x)):
            self.assertTrue(np.shares_memory(frame[name].to_numpy(copy=False), original))
        expected = ma.group_aggregate(frame, "k", self.plan, execution="cpu")
        fused = _aggregate.fused_reductions

        def mutate_after_snapshots(*args, **kwargs):
            # Native inputs have already been captured. A CPU-only float read
            # must still use that snapshot, not the live pandas backing array.
            keys.fill(-12)
            a.fill(np.iinfo(np.int32).min)
            b.fill(np.iinfo(np.int32).max)
            x.fill(np.nan)
            return fused(*args, **kwargs)

        before = self.ctx.counters()
        with patch.object(_aggregate, "fused_reductions", side_effect=mutate_after_snapshots), \
                patch.object(_aggregate, "single_reductions", side_effect=AssertionError("unexpected fallback")):
            actual = ma.group_aggregate(frame, "k", self.plan, execution="gpu", output="pandas")
        self.assertEqual(self.ctx.counters()["gpu_operations"] - before["gpu_operations"], 1)
        self.assertEqual(actual.columns.tolist(), expected.column_names)
        for name in expected.column_names:
            left, right = expected[name].to_numpy(), actual[name].to_numpy()
            self.assertEqual(left.dtype, right.dtype)
            if left.dtype == np.float64:
                left, right = left.view(np.uint64), right.view(np.uint64)
            np.testing.assert_array_equal(left, right)

        # A later call must capture newly changed values rather than retain
        # either the old snapshots or the intermediate NaN-filled inputs.
        keys.fill(7)
        a.fill(1)
        b.fill(2)
        x.fill(3.)
        updated = ma.group_aggregate(frame, "k", self.plan, execution="gpu", output="pandas")
        self.assertEqual(updated.to_dict("list"), {
            "k": [7], "sum_x": [3. * rows], "mean_b": [2.],
            "sum_a": [rows], "mean_x": [3.], "n": [rows]})

    def test_missing_values_fall_back_independently(self):
        frame = pd.DataFrame({"k": np.array([1, 2, 1, 2, 3], dtype=np.int32),
                              "a": np.array([7, -1, 0, 8, 9], np.int32),
                              "b": np.array([0, 7, 5, -4, 1], np.int32),
                              "x": np.array([np.nan, 2., 4., np.nan, np.nan])})
        got = self.compare(frame, expect_fused=False)
        self.assertEqual(got["n"].tolist(), [2, 2, 1])
        self.assertEqual(got["sum_x"].tolist(), [4., 2., 0.])
        nullable = pa.table({"k": pa.array([1, 1, None, 2], pa.int32()),
                             "a": pa.array([None, 9, 7, None], pa.int32()),
                             "b": pa.array([-1, None, 5, 7], pa.int32()),
                             "x": pa.array([4., None, 9., None], pa.float64())})
        self.compare(nullable, expect_fused=False)


if __name__ == "__main__":
    unittest.main()
