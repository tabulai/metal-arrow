"""metal_arrow.pandas: results must equal unpatched pandas, and supported calls
must actually run natively (dispatch counters), not silently fall back.

    PYTHONPATH=python python3 -B -m unittest discover -s tests/pandas -v
"""
import sys
import threading
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import metal_arrow.pandas as mp  # noqa: E402
from metal_arrow import _residency  # noqa: E402
from metal_arrow._context import get_context  # noqa: E402

try:
    get_context()
    NATIVE = True
except OSError:
    NATIVE = False


def frame(n=5000, seed=7):
    rng = np.random.default_rng(seed)
    a = pd.array(rng.integers(-50, 50, n), dtype="int64[pyarrow]")
    a[rng.random(n) < 0.1] = pd.NA
    f = rng.standard_normal(n)
    f[rng.random(n) < 0.02] = -0.0
    flags = pd.array(rng.random(n) < 0.5, dtype="bool[pyarrow]")
    flags[rng.random(n) < 0.05] = pd.NA
    return pd.DataFrame({
        "g": pd.array(rng.integers(0, 20, n), dtype="int32[pyarrow]"),
        "a": a,
        "f": pd.array(f, dtype="float64[pyarrow]"),
        "flag": flags,
        "ts": pd.Series(pd.date_range("2024-01-01", periods=n, freq="min", tz="Europe/Berlin"))
               .astype(pd.ArrowDtype(pa.timestamp("us", tz="Europe/Berlin"))).array,
        "s": pd.array([f"v{i % 13}" for i in range(n)], dtype="string[pyarrow]"),
        "cat": pd.Categorical(rng.choice(["lo", "mid", "hi"], n), categories=["lo", "mid", "hi"], ordered=True),
    }, index=pd.Index(rng.integers(0, n // 2, n), name="label"))


@unittest.skipUnless(NATIVE, "libmetalarrow is unavailable")
class DropInTest(unittest.TestCase):
    def setUp(self):
        if pd.__version__ == "3.1.1":
            from r4_pilot_test_support import staged_pilot
            self.enterContext(staged_pilot())
        mp.enable(min_rows=0, strict=True)
        if not mp.status()["installed"]:
            self.skipTest("no pandas hooks available on this host/version")
        mp.reset_stats()

    def tearDown(self):
        mp.disable()

    def compare(self, fn, *ops):
        with mp.disabled():
            expected = fn()
        before = mp.status()["calls"]
        actual = fn()
        after = mp.status()["calls"]
        if isinstance(expected, pd.DataFrame):
            pd.testing.assert_frame_equal(actual, expected)
        elif isinstance(expected, pd.Series):
            pd.testing.assert_series_equal(actual, expected)
        else:
            np.testing.assert_array_equal(actual, expected)
        for op in ops:
            self.assertGreater(after.get(op, {}).get("native", 0), before.get(op, {}).get("native", 0),
                               f"{op} did not run natively")
        return actual

    def test_iloc_take(self):
        df = frame()
        positions = np.random.default_rng(1).integers(0, len(df), 3000)
        self.compare(lambda: df.iloc[positions], "take")
        self.compare(lambda: df.iloc[-positions - 1], "take")  # negative positions
        self.compare(lambda: df.take(positions[:0]))           # empty

    def test_reindex_fill(self):
        s = frame()["a"].reset_index(drop=True)
        self.compare(lambda: s.reindex([5, 1, 10**7, 3]), "take")  # missing label -> null fill

    def test_boolean_filter(self):
        df = frame()
        self.compare(lambda: df[df["a"] > 0], "take")
        self.compare(lambda: df.loc[(df["f"] > 0).to_numpy()], "take")
        s = df["f"]
        self.compare(lambda: s[(s > 0).to_numpy()], "filter")
        self.compare(lambda: df[df["a"] > 10**6])                 # empty result

    def test_sort_single_key(self):
        df = frame()
        for column in ("a", "f", "flag", "ts", "g"):
            for ascending in (True, False):
                for na_position in ("first", "last"):
                    # An already-sorted result (ts ascending) skips pandas' gather.
                    self.compare(lambda: df.sort_values(column, ascending=ascending, na_position=na_position),
                                 "argsort")
        self.compare(lambda: df["a"].sort_values(), "argsort")
        self.compare(lambda: df["f"].argsort().to_numpy(), "argsort")

    def test_sort_nan_float(self):
        f = pd.Series(pd.array([1.0, None, 0.5, 3.0, -0.0, 0.0], dtype="float64[pyarrow]"))
        nan = pd.Series(pd.arrays.ArrowExtensionArray(pa.chunked_array([pa.array([np.nan, 1.0, None, 0.5, 0.0])])))
        for s in (f, nan):
            for ascending in (True, False):
                for na_position in ("first", "last"):
                    self.compare(lambda: s.sort_values(ascending=ascending, na_position=na_position), "argsort")

    def test_sort_multi_key(self):
        df = frame()
        self.compare(lambda: df.sort_values(["g", "a"], ascending=[True, False]), "lexsort", "take")
        self.compare(lambda: df.sort_values(["flag", "ts", "f"], na_position="first"), "lexsort")
        self.compare(lambda: df.sort_values(["g", "a"], ascending=False), "lexsort")

    def test_fallbacks_are_exact(self):
        df = frame()
        before = mp.status()["calls"]
        self.compare(lambda: df.sort_values(["g", "s"]))           # string key: original path
        self.compare(lambda: df.sort_values(["cat", "a"]))         # categorical ordering: original path
        self.compare(lambda: df.sort_values("a", key=lambda s: -s))
        self.compare(lambda: df["s"].iloc[[3, 1, 2]])
        after = mp.status()["calls"]
        self.assertEqual(after.get("lexsort", {}).get("native", 0), before.get("lexsort", {}).get("native", 0))

    def test_nan_multi_key_falls_back(self):
        nan = pd.arrays.ArrowExtensionArray(pa.chunked_array([pa.array([np.nan, 1.0, 1.0, np.nan, 0.0])]))
        df = pd.DataFrame({"x": nan, "y": pd.array([1, 2, 3, 4, 5], dtype="int64[pyarrow]")})
        self.compare(lambda: df.sort_values(["x", "y"]))
        self.assertIn("lexsort: float key with NaN", mp.status()["fallback_reasons"])

    def test_signed_zero_multi_key_raises_like_pandas(self):
        # Stock pandas raises when a float sort key holds both -0.0 and +0.0
        # (Categorical categories must be unique); the patch must not sort there.
        for dtype in ("float64[pyarrow]", "float32[pyarrow]"):
            df = pd.DataFrame({"x": pd.array([1.0, -0.0, 0.0, 2.0], dtype=dtype),
                               "y": pd.array([3, 1, 2, 0], dtype="int64[pyarrow]")})
            with mp.disabled():
                with self.assertRaises(ValueError) as stock:
                    df.sort_values(["x", "y"])
            with self.assertRaises(ValueError) as patched:
                df.sort_values(["x", "y"])
            self.assertEqual(str(patched.exception), str(stock.exception))
            self.assertIn("lexsort: float key with -0.0 and +0.0", mp.status()["fallback_reasons"])
            # One zero sign alone keeps the native route.
            single_sign = df.assign(x=pd.array([1.0, -0.0, -0.0, None], dtype=dtype))
            self.compare(lambda: single_sign.sort_values(["x", "y"]), "lexsort")

    def test_threshold_and_disable(self):
        df = frame(200)
        mp.configure(min_rows=10**9)
        self.compare(lambda: df.sort_values("a"))
        self.assertIn("argsort: below threshold", mp.status()["fallback_reasons"])
        mp.configure(min_rows=0)
        mp.disable(restore=True)
        from pandas.core.arrays.arrow.array import ArrowExtensionArray
        self.assertEqual(ArrowExtensionArray.take.__module__, "pandas.core.arrays.arrow.array")
        mp.enable(min_rows=0, strict=True)
        self.compare(lambda: df.sort_values("a"), "argsort")

    def test_residency_reuses_columns_and_results(self):
        df = frame(20000)
        mp.reset_stats()
        sorted_df = df.sort_values(["g", "a"])
        hits = mp.status()["residency"]["hits"]
        with mp.disabled():
            expected = sorted_df.sort_values("f")
        self.compare(lambda: sorted_df.sort_values("f"), "argsort")
        self.assertGreater(mp.status()["residency"]["hits"], hits)  # sorted columns came back resident
        pd.testing.assert_frame_equal(sorted_df.sort_values("f"), expected)

    def test_threads(self):
        df = frame(20000)
        with mp.disabled():
            expected = df.sort_values(["g", "a"])
        errors = []

        def work():
            try:
                for _ in range(5):
                    pd.testing.assert_frame_equal(df.sort_values(["g", "a"]), expected)
            except Exception as error:  # pragma: no cover - reported below
                errors.append(error)

        threads = [threading.Thread(target=work) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])

    def test_gpu_dispatch(self):
        context = get_context()
        if not context.metal:
            self.skipTest("CPU-only library")
        before = context.counters()["gpu_dispatches"]
        self.compare(lambda: frame(50000).sort_values(["g", "a"]), "lexsort")
        self.assertGreater(context.counters()["gpu_dispatches"], before)

    @classmethod
    def tearDownClass(cls):
        _residency.clear()


if __name__ == "__main__":
    unittest.main()
