"""Accelerator mode: sorts on pandas' default NumPy-backed columns, the three
ways to switch the mode on, and the report of which calls ran where.

    PYTHONPATH=python python3 -B -m unittest discover -s tests/pandas -v
"""
from concurrent.futures import ThreadPoolExecutor
import itertools
import os
import re
import subprocess
import sys
import tempfile
import textwrap
from threading import Barrier
import unittest
from importlib.util import find_spec
from unittest import mock
from pathlib import Path

import numpy as np
import pandas as pd

PYTHON_DIR = str(Path(__file__).resolve().parents[2] / "python")
sys.path.insert(0, PYTHON_DIR)

import metal_arrow.pandas as mp  # noqa: E402
from metal_arrow._context import get_context  # noqa: E402
from metal_arrow.pandas import _patch  # noqa: E402

try:
    get_context()
    NATIVE = True
except OSError:
    NATIVE = False

PANDAS_3 = int(pd.__version__.split(".")[0]) >= 3


def default_frame(n=4000, seed=3):
    """What pandas builds by default: NumPy-backed numbers, datetime arrays, str labels."""
    rng = np.random.default_rng(seed)
    f = np.where(rng.random(n) < 0.05, np.nan, rng.integers(-3, 4, n) * 0.5)
    f[rng.random(n) < 0.05] = -0.0
    day = pd.Series(pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 40, n), unit="D"))
    day[rng.random(n) < 0.03] = pd.NaT
    return pd.DataFrame({
        "i": rng.integers(-20, 20, n),
        "small": rng.integers(-100, 100, n).astype(np.int8),
        "big": rng.integers(0, 2**63, n, dtype=np.uint64) * 2 + 1,
        "f": f,
        "f32": rng.normal(size=n).astype(np.float32),
        "flag": rng.random(n) < 0.4,
        "day": day.to_numpy(),
        "zoned": day.dt.tz_localize("Europe/Berlin").array,
        "wait": pd.to_timedelta(rng.integers(0, 50, n), unit="h"),
        "label": rng.choice(["a", "b", "c"], n),
        "payload": rng.normal(size=n),
    }, index=pd.Index(rng.integers(0, n // 2, n), name="row"))


@unittest.skipUnless(NATIVE, "libmetalarrow is unavailable")
class NumpySortTest(unittest.TestCase):
    def setUp(self):
        mp.install(min_rows=0, strict=True)
        if "nargsort" not in _patch._installed:
            self.skipTest("no NumPy sort hook available on this pandas version")
        mp.reset_stats()

    def tearDown(self):
        mp.disable()

    def native_calls(self, op):
        return mp.status()["calls"].get(op, {}).get("native", 0)

    def assert_same(self, actual, expected):
        if isinstance(expected, pd.DataFrame):
            pd.testing.assert_frame_equal(actual, expected)
        elif isinstance(expected, pd.Series):
            pd.testing.assert_series_equal(actual, expected)
        elif isinstance(expected, pd.Index):
            pd.testing.assert_index_equal(actual, expected)
        else:
            np.testing.assert_array_equal(actual, expected)

    def test_single_key_is_pandas_stable_order_for_every_kind(self):
        df = default_frame()
        for column in ("i", "small", "big", "f", "f32", "flag", "day", "zoned", "wait"):
            for ascending, na_position in itertools.product((True, False), ("last", "first")):
                with self.subTest(column=column, ascending=ascending, na_position=na_position):
                    with mp.disabled():
                        expected = df.sort_values(column, kind="stable", ascending=ascending, na_position=na_position)
                    before = self.native_calls("numpy_argsort")
                    for kind in ("quicksort", "stable", "mergesort", "heapsort"):
                        self.assert_same(df.sort_values(column, kind=kind, ascending=ascending,
                                                        na_position=na_position), expected)
                    self.assertEqual(self.native_calls("numpy_argsort"), before + 4)

    def test_concurrent_numpy_sorts_keep_their_own_gpu_scratch(self):
        if not get_context().metal:
            self.skipTest("requires Metal storage")
        workers, calls = 8, 60
        start = Barrier(workers)

        def sort_rows(worker):
            start.wait()
            for call in range(calls):
                rng = np.random.default_rng(worker * 100_003 + call)
                keys = rng.integers(-500, 500, int(rng.integers(32, 4000)))
                frame = pd.DataFrame({"key": keys})
                actual = frame.sort_values("key", kind="stable").index.to_numpy()
                np.testing.assert_array_equal(actual, np.argsort(keys, kind="stable"))

        with mock.patch.object(_patch.r.config, "execution", _patch._ffi.GPU):
            with ThreadPoolExecutor(workers) as pool:
                list(pool.map(sort_rows, range(workers)))
        self.assertEqual(self.native_calls("numpy_argsort"), workers * calls)

    def test_multi_key_equals_pandas(self):
        df = default_frame()
        cases = [
            (["i", "f"], True), (["flag", "day", "small"], [True, False, True]), (["f", "i"], False),
            (["zoned", "big"], [False, True]), (["wait", "f32", "i"], True), (["f32", "f"], [False, False]),
        ]
        for (by, ascending), na_position in itertools.product(cases, ("last", "first")):
            with self.subTest(by=by, ascending=ascending, na_position=na_position):
                with mp.disabled():
                    expected = df.sort_values(by, ascending=ascending, na_position=na_position)
                before = self.native_calls("numpy_lexsort")
                self.assert_same(df.sort_values(by, ascending=ascending, na_position=na_position), expected)
                self.assertEqual(self.native_calls("numpy_lexsort"), before + 1)

    def test_arrow_backed_and_numpy_backed_keys_sort_together(self):
        df = default_frame()
        df["arrow"] = pd.array(df["i"].to_numpy() % 7, dtype="int32[pyarrow]")
        with mp.disabled():
            expected = df.sort_values(["arrow", "f"], ascending=[False, True])
        self.assert_same(df.sort_values(["arrow", "f"], ascending=[False, True]), expected)
        self.assertEqual(self.native_calls("numpy_lexsort"), 1)

    def test_series_index_masked_and_categorical_values(self):
        df = default_frame()
        masked = pd.Series(pd.array(df["i"].to_numpy(), dtype="Int64"))
        masked[::11] = pd.NA
        category = pd.Series(pd.Categorical(df["label"], categories=["c", "a", "b"], ordered=True))
        category[::13] = np.nan
        calls = {
            "series": lambda: df["f"].sort_values(kind="stable", ascending=False, na_position="first"),
            "argsort": lambda: df["i"].argsort(kind="stable"),
            "index": lambda: pd.Index(df["i"].to_numpy()).sort_values(),
            "datetime index": lambda: pd.DatetimeIndex(df["day"]).sort_values(ascending=False),
            "masked": lambda: masked.sort_values(kind="stable"),
            "masked descending": lambda: masked.sort_values(kind="stable", ascending=False, na_position="first"),
            "categorical": lambda: category.sort_values(kind="stable"),
            "sort_index": lambda: df.set_index("day").sort_index(kind="stable"),
        }
        for name, call in calls.items():
            with self.subTest(name=name):
                with mp.disabled():
                    expected = call()
                before = self.native_calls("numpy_argsort")
                self.assert_same(call(), expected)
                if name == "argsort" and not PANDAS_3:
                    continue  # pandas 2 sorts a Series' NumPy values with np.argsort itself
                self.assertGreater(self.native_calls("numpy_argsort"), before, f"{name} stayed on pandas")

    def test_keys_the_native_sort_does_not_take_stay_on_pandas(self):
        df = default_frame(300)
        df["half"] = df["f32"].astype(np.float16)
        df["text"] = df["label"].astype(object)
        df["complex"] = df["payload"].to_numpy() + 1j
        swapped = pd.Series(df["i"].to_numpy().astype(">i8"))
        calls = {
            "object key": lambda: df.sort_values(["i", "text"]),
            "str key": lambda: df.sort_values(["i", "label"]),
            "float16": lambda: df.sort_values("half", kind="stable"),
            "complex": lambda: df.sort_values("complex", kind="stable"),
            "byte-swapped": lambda: swapped.sort_values(kind="stable"),
            "key function": lambda: df.sort_values("i", kind="stable", key=lambda values: -values),
            "multi-key function": lambda: df.sort_values(["i", "f"], key=lambda values: values * -1),
        }
        for name, call in calls.items():
            with self.subTest(name=name):
                with mp.disabled():
                    expected = call()
                mp.reset_stats()
                self.assert_same(call(), expected)
                # The key function is applied by pandas before any hook, so only
                # its mapped values may sort natively.
                if "function" not in name:
                    self.assertEqual(self.native_calls("numpy_lexsort"), 0)
        reasons = mp.status()["fallback_reasons"]
        self.assertFalse(any("native error" in reason for reason in reasons), reasons)

    def test_numpy_sorts_have_their_own_thresholds(self):
        df = default_frame()
        mp.configure(min_rows={"numpy_argsort": 10**9})
        try:
            with mp.disabled():
                expected = df.sort_values("i", kind="stable")
            self.assert_same(df.sort_values("i", kind="stable"), expected)
            self.assertIn("numpy_argsort: below threshold", mp.status()["fallback_reasons"])
            self.assertEqual(self.native_calls("numpy_argsort"), 0)
            df.sort_values(["i", "f"])
            self.assertEqual(self.native_calls("numpy_lexsort"), 1)
        finally:
            mp.configure(min_rows={"numpy_argsort": 0})

    def test_several_keys_with_few_distinct_values_stay_on_pandas(self):
        # pandas is fast at them. The rule applies with a row threshold in
        # force; a zero threshold sends every supported sort to metal-arrow.
        df = default_frame()
        mp.configure(min_rows={"numpy_lexsort": 1})
        try:
            for by, native in ((["i", "flag"], 0), (["small", "day", "i"], 0), (["i", "payload"], 1),
                               (["flag", "f32"], 1)):
                with self.subTest(by=by):
                    with mp.disabled():
                        expected = df.sort_values(by)
                    mp.reset_stats()
                    self.assert_same(df.sort_values(by), expected)
                    self.assertEqual(self.native_calls("numpy_lexsort"), native)
                    self.assertEqual("numpy_lexsort: few distinct key values" in mp.status()["fallback_reasons"],
                                     not native)
        finally:
            mp.configure(min_rows={"numpy_lexsort": 0})

    def test_many_rows_dispatch_on_the_gpu(self):
        context = get_context()
        if not context.metal:
            self.skipTest("CPU-only library")
        df = default_frame(300_000, seed=9)
        with mp.disabled():
            one, two = df.sort_values("f", kind="stable"), df.sort_values(["flag", "day", "i"])
        before = context.counters()["gpu_dispatches"]
        self.assert_same(df.sort_values("f"), one)
        self.assert_same(df.sort_values(["flag", "day", "i"]), two)
        self.assertGreater(context.counters()["gpu_dispatches"], before)


@unittest.skipUnless(NATIVE, "libmetalarrow is unavailable")
class GatherTest(unittest.TestCase):
    """The gather behind take, iloc, Boolean filtering and reordering (ADR 0012)."""

    def setUp(self):
        mp.install(min_rows=0, strict=True)
        if "numpy_take" not in mp.status()["accelerator_hooks"]:
            self.skipTest("no gather hook for this pandas version")
        # The frames here are small: let every gather split between threads.
        self.enterContext(mock.patch.object(_patch, "_GATHER_TASK", 1))
        mp.reset_stats()

    def tearDown(self):
        mp.uninstall()

    def gathers(self):
        return mp.status()["calls"].get("numpy_take", {}).get("native", 0)

    def same(self, call, *, expect_gather=True):
        with mp.disabled():
            expected = call()
        before = self.gathers()
        actual = call()
        if isinstance(expected, pd.DataFrame):
            pd.testing.assert_frame_equal(actual, expected)
            for (_, got), (_, want) in zip(actual.items(), expected.items()):
                self.assertEqual(got.dtype, want.dtype)
        elif isinstance(expected, pd.Series):
            pd.testing.assert_series_equal(actual, expected)
        else:
            np.testing.assert_array_equal(actual, expected)
            self.assertEqual(actual.dtype, expected.dtype)
        if expect_gather:
            self.assertGreater(self.gathers(), before, "the gather stayed on pandas")
        return actual

    def test_row_selection_equals_pandas(self):
        df = default_frame(3000)
        rng = np.random.default_rng(5)
        positions = rng.integers(0, len(df), 5000)
        mask = rng.random(len(df)) < 0.4
        self.same(lambda: df.iloc[positions])
        self.same(lambda: df.iloc[np.sort(positions)])
        self.same(lambda: df.take(positions[:10]))
        self.same(lambda: df[mask])
        self.same(lambda: df.loc[df["i"] > 0, ["f", "day", "payload"]])
        self.same(lambda: df.sort_values(["i", "f"]))
        self.same(lambda: df.sort_values("day", kind="stable", ascending=False))
        self.same(lambda: df["payload"].iloc[positions])
        self.same(lambda: df.drop_duplicates("i"))
        self.same(lambda: df.sample(frac=0.5, random_state=3))
        self.same(lambda: df.nlargest(50, "payload"))

    def test_every_fixed_width_dtype_and_block_layout(self):
        rng = np.random.default_rng(8)
        n = 2000
        positions = rng.integers(0, n, 3 * n)
        columns = {
            "int8": rng.integers(-100, 100, n).astype(np.int8), "uint16": rng.integers(0, 60000, n).astype(np.uint16),
            "int32": rng.integers(-10**9, 10**9, n).astype(np.int32), "uint64": rng.integers(0, 2**63, n, dtype=np.uint64) * 2,
            "float16": rng.normal(size=n).astype(np.float16), "float32": rng.normal(size=n).astype(np.float32),
            "float64": np.where(rng.random(n) < 0.1, np.nan, rng.normal(size=n)), "bool": rng.random(n) < 0.5,
            "complex64": (rng.normal(size=n) + 1j * rng.normal(size=n)).astype(np.complex64),
            "datetime_us": (np.datetime64("2024-01-01", "us") + rng.integers(0, 10**9, n).astype("timedelta64[us]")),
            "datetime_ns": (np.datetime64("2024-01-01", "ns") + rng.integers(0, 10**9, n).astype("timedelta64[ns]")),
            "timedelta": rng.integers(0, 10**6, n).astype("timedelta64[ms]"),
        }
        for name, values in columns.items():
            with self.subTest(dtype=name):
                series = pd.Series(values)
                self.same(lambda: series.iloc[positions])
                self.same(lambda: pd.DataFrame({"a": values}).iloc[positions])
        # Several columns of one dtype share a block; a frame that wraps a
        # two-dimensional array without copying holds it in Fortran order.
        wide = pd.DataFrame({f"c{i}": rng.normal(size=n) for i in range(4)})
        from_matrix = pd.DataFrame(rng.integers(0, 99, (n, 5)), copy=False)
        self.assertTrue(from_matrix._mgr.blocks[0].values.flags.f_contiguous)
        for frame in (wide, from_matrix, wide.iloc[::2], wide.iloc[:, ::2], from_matrix.iloc[::3, 1:]):
            taken = self.same(lambda: frame.iloc[positions[positions < len(frame)]])
            self.assertTrue(taken._mgr.blocks[0].values.flags.writeable)
        with mp.disabled():
            reference = from_matrix.iloc[positions]._mgr.blocks[0].values.flags
        flags = from_matrix.iloc[positions]._mgr.blocks[0].values.flags
        self.assertEqual((flags.c_contiguous, flags.f_contiguous), (reference.c_contiguous, reference.f_contiguous))
        frozen = np.arange(n, dtype=np.int64)
        frozen.setflags(write=False)
        self.same(lambda: pd.Series(frozen).iloc[positions])

    def test_missing_positions_fill_and_promote_like_pandas(self):
        df = default_frame(1000).reset_index(drop=True)
        missing = np.r_[np.arange(0, 2000, 2), [10**9]]
        # Integers become floats with NaN, datetimes get NaT, floats keep their type.
        filled = self.same(lambda: df[["i", "small", "big", "f", "f32", "day", "wait", "payload"]].reindex(missing))
        self.assertEqual(filled["i"].dtype, np.float64)
        self.assertTrue(filled["day"].isna().any())
        self.same(lambda: df[["i", "f"]].reindex(missing, fill_value=7))
        self.same(lambda: df["i"].reindex(missing))
        self.same(lambda: pd.DataFrame(np.arange(6000.0).reshape(1000, 6), copy=False).reindex(missing))
        # A Boolean column filled with NaN becomes object, which pandas builds itself.
        mp.reset_stats()
        self.same(lambda: df[["flag"]].reindex(missing), expect_gather=False)
        self.assertIn("numpy_take: missing positions fill to object", mp.status()["fallback_reasons"])
        # So does a fill that changes the dtype of a Fortran-ordered block, which pandas
        # fills with a kernel that holds the interpreter lock.
        self.same(lambda: pd.DataFrame(np.arange(6000).reshape(1000, 6), copy=False).reindex(missing),
                  expect_gather=False)
        self.assertIn("numpy_take: missing positions turn int64 into float64", mp.status()["fallback_reasons"])

    def test_gathers_that_are_not_fixed_width_stay_on_pandas(self):
        df = default_frame(1000).reset_index(drop=True)
        df["text"] = df["label"].astype(object)
        df["wide"] = df["payload"].to_numpy() + 1j
        mp.reset_stats()
        self.same(lambda: df["text"].iloc[[5, 3, 1]], expect_gather=False)
        self.same(lambda: df["wide"].iloc[[5, 3, 1]], expect_gather=False)
        self.same(lambda: df.iloc[:0], expect_gather=False)
        self.assertEqual(self.gathers(), 0)

    def test_threshold_counts_elements_and_enable_alone_leaves_the_gather_to_pandas(self):
        df = pd.DataFrame({"a": np.arange(1000.0), "b": np.arange(1000.0)})
        positions = np.arange(1000)[::-1].copy()
        mp.configure(min_rows={"numpy_take": 2001})
        try:
            self.same(lambda: df.iloc[positions], expect_gather=False)
            mp.configure(min_rows={"numpy_take": 2000})
            self.same(lambda: df.iloc[positions])
        finally:
            mp.configure(min_rows={"numpy_take": 0})
        mp.uninstall()
        mp.enable(min_rows=0, strict=True)
        status = mp.status()
        self.assertEqual(status["accelerator_hooks"], [])
        self.assertNotIn("numpy_take", status["operations"])
        import pandas.core.array_algos.take as take
        self.assertEqual(take._take_nd_ndarray.__module__, "pandas.core.array_algos.take")
        mp.install(min_rows=0, strict=True)
        self.assertIs(take._take_nd_ndarray, _patch._take_nd_ndarray)
        self.assertIn("numpy_take", mp.status()["operations"])

    def test_untested_pandas_versions_do_not_get_the_private_hook(self):
        mp.uninstall()
        with mock.patch.object(pd, "__version__", "9.9.0"):
            mp.install(min_rows=0, strict=True)
            status = mp.status()
        self.assertTrue(status["installed"])
        self.assertEqual(status["accelerator_hooks"], [])
        df = default_frame(500)
        self.same(lambda: df.sort_values(["i", "f"]), expect_gather=False)

    def test_concurrent_gathers_and_a_replaced_pool(self):
        import threading
        df = default_frame(20000)
        positions = np.random.default_rng(1).integers(0, len(df), 60000)
        with mp.disabled():
            expected = df.iloc[positions]
        errors = []

        def work():
            try:
                for _ in range(5):
                    pd.testing.assert_frame_equal(df.iloc[positions], expected)
            except Exception as error:  # pragma: no cover - reported below
                errors.append(error)

        threads = [threading.Thread(target=work) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])
        # A forked child starts without the pool's threads and builds its own.
        first = _patch._pool()
        _patch._forget_pool()
        pd.testing.assert_frame_equal(df.iloc[positions], expected)
        self.assertIsNot(_patch._pool(), first)
        first.shutdown()


@unittest.skipUnless(NATIVE, "libmetalarrow is unavailable")
class MergeTest(unittest.TestCase):
    """Merge key matching through the native unique-key lookup (ADR 0012)."""

    def setUp(self):
        mp.install(min_rows=0, strict=True)
        if "numpy_join" not in mp.status()["accelerator_hooks"]:
            self.skipTest("no merge hook for this pandas version")
        self.enterContext(mock.patch.object(_patch, "_GATHER_TASK", 1))
        mp.reset_stats()
        rng = np.random.default_rng(12)
        n, m = 3000, 400
        self.orders = pd.DataFrame({
            "customer_id": rng.integers(0, m + m // 4, n), "amount": rng.normal(size=n),
            "qty": rng.integers(1, 9, n).astype(np.int32), "note": rng.choice(["a", "b"], n),
            "day": pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 60, n), unit="D"),
        })
        self.customers = pd.DataFrame({
            "customer_id": rng.permutation(m), "region": rng.integers(0, 9, m), "score": rng.normal(size=m),
            "active": rng.random(m) < 0.5, "name": [f"c{i}" for i in range(m)],
        })
        self.days = pd.DataFrame({"day": pd.date_range("2024-01-01", periods=45, freq="D")[::-1],
                                  "holiday": np.arange(45) % 7 == 0})

    def tearDown(self):
        mp.uninstall()

    def matched(self):
        return mp.status()["calls"].get("numpy_join", {}).get("native", 0)

    def same(self, call, natively=1):
        with mp.disabled():
            expected = call()
        before = self.matched()
        actual = call()
        pd.testing.assert_frame_equal(actual, expected)
        self.assertEqual(self.matched() - before, natively)
        return actual

    def test_unique_right_keys_match_natively(self):
        orders, customers, days = self.orders, self.customers, self.days
        self.same(lambda: orders.merge(customers, on="customer_id", how="left"))
        self.same(lambda: orders.merge(customers, on="customer_id"))
        self.same(lambda: orders.merge(customers, on="customer_id", how="left", validate="m:1", indicator=True))
        self.same(lambda: orders.merge(customers.rename(columns={"customer_id": "id"}), left_on="customer_id",
                                       right_on="id", how="left"))
        self.same(lambda: orders.merge(customers.assign(amount=1.5), on="customer_id", suffixes=("_order", "_customer")))
        self.same(lambda: orders.merge(days, on="day", how="left"))
        self.same(lambda: orders.merge(days, on="day"))
        every = orders.assign(customer_id=orders["customer_id"] % len(customers))
        self.same(lambda: every.merge(customers, on="customer_id", how="left"))
        self.same(lambda: every.merge(customers, on="customer_id"))
        # The same rows in the same order on both sides: pandas reports that as no reordering.
        self.same(lambda: customers.merge(customers[["customer_id", "score"]], on="customer_id", how="left",
                                          suffixes=("", "_again")))
        narrow = orders.astype({"customer_id": np.int32})
        self.same(lambda: narrow.merge(customers.astype({"customer_id": np.int32}), on="customer_id", how="left"))

    def test_unmatched_rows_fill_right_columns_like_pandas(self):
        result = self.same(lambda: self.orders.merge(self.customers, on="customer_id", how="left"))
        self.assertTrue(result["region"].isna().any())
        self.assertEqual(result["region"].dtype, np.float64)
        self.assertEqual(result["active"].dtype, object)
        self.assertGreater(mp.status()["calls"]["numpy_take"]["native"], 0)

    def test_merges_only_pandas_can_match_stay_on_pandas(self):
        orders, customers = self.orders, self.customers
        repeated = pd.concat([customers, customers.head(3)])
        cases = {
            "right keys repeat": lambda: orders.merge(repeated, on="customer_id", how="left"),
            "one to many": lambda: customers.merge(orders, on="customer_id"),
            "outer": lambda: orders.merge(customers, on="customer_id", how="outer"),
            "right": lambda: orders.merge(customers, on="customer_id", how="right"),
            "sorted": lambda: orders.merge(customers, on="customer_id", sort=True),
            "two keys": lambda: orders.merge(customers.assign(qty=np.int32(3)), on=["customer_id", "qty"]),
            "float key": lambda: orders.astype({"customer_id": float}).merge(customers.astype({"customer_id": float}),
                                                                           on="customer_id"),
            "key types differ": lambda: orders.astype({"customer_id": np.int32}).merge(customers, on="customer_id"),
            "text key": lambda: orders.merge(pd.DataFrame({"note": ["a", "b"], "weight": [1, 2]}), on="note"),
            "empty left": lambda: orders.head(0).merge(customers, on="customer_id", how="left"),
            "empty right": lambda: orders.merge(customers.head(0), on="customer_id", how="left"),
            "index join": lambda: orders.join(customers.set_index("customer_id"), on="customer_id"),
        }
        for name, call in cases.items():
            with self.subTest(name=name):
                self.same(call, natively=0)
        reasons = mp.status()["fallback_reasons"]
        self.assertIn("numpy_join: right keys repeat", reasons)
        self.assertIn("numpy_join: key types differ", reasons)
        self.assertIn("numpy_join: key type float64", reasons)

    def test_the_same_sorted_keys_on_both_sides_stay_on_pandas(self):
        rng = np.random.default_rng(14)
        n = 4096
        left = pd.DataFrame({"id": np.arange(n) * 3, "a": rng.normal(size=n)})
        right = pd.DataFrame({"id": np.arange(n) * 3, "b": rng.integers(0, 9, n)})
        # pandas sees that the keys are equal and matches nothing.
        for how in ("left", "inner"):
            with self.subTest(how=how):
                self.same(lambda: left.merge(right, on="id", how=how), natively=0)
        self.assertIn("numpy_join: same sorted keys on both sides", mp.status()["fallback_reasons"])
        # A sample decides. Where it misses a difference pandas still matches the keys.
        other = right.copy()
        other.loc[1, "id"] = 10**9
        self.same(lambda: left.merge(other, on="id", how="left"), natively=0)
        # The same keys in no order are worth the native lookup.
        order = rng.permutation(n)
        shuffled_left, shuffled_right = left.iloc[order], right.iloc[order]
        self.same(lambda: shuffled_left.merge(shuffled_right, on="id"))
        self.same(lambda: left.merge(right.iloc[::-1], on="id", how="left"))

    def test_join_on_the_right_index_is_matched_natively_only_for_inner_joins(self):
        # pandas finds the rows of a left join on the right frame's index, and of a
        # join of two indexes, without get_join_indexers. DataFrame.join does a
        # left join by default.
        orders, customers = self.orders, self.customers.set_index("customer_id")
        cases = {
            "join, default left": (lambda: orders.join(customers, on="customer_id"), 0),
            "join, left": (lambda: orders.join(customers, on="customer_id", how="left"), 0),
            "join, inner": (lambda: orders.join(customers, on="customer_id", how="inner"), 1),
            "merge, right_index, left": (lambda: orders.merge(customers, left_on="customer_id", right_index=True,
                                                              how="left"), 0),
            "merge, right_index, inner": (lambda: orders.merge(customers, left_on="customer_id", right_index=True), 1),
            "index to index": (lambda: orders.set_index("customer_id").join(customers, how="inner"), 0),
        }
        for name, (call, natively) in cases.items():
            with self.subTest(name=name):
                self.same(call, natively=natively)

    def test_threads_drop_unmatched_rows_in_order(self):
        rng = np.random.default_rng(13)
        customers = pd.DataFrame({"customer_id": rng.permutation(50_000)[:40_000], "region": rng.integers(0, 9, 40_000)})
        orders = pd.DataFrame({"customer_id": rng.integers(0, 50_000, 400_000), "amount": rng.normal(size=400_000)})
        for how in ("inner", "left"):
            with self.subTest(how=how):
                self.same(lambda: orders.merge(customers, on="customer_id", how=how))
        # One row per thread at least, so that every boundary between threads
        # falls inside these keys: runs where no row matches, then every row.
        keys = np.r_[np.full(1000, 10**6), rng.integers(0, len(self.customers), 1500),
                     rng.integers(0, 2 * len(self.customers), 500)]
        runs = pd.DataFrame({"customer_id": keys, "amount": rng.normal(size=len(keys))})
        with mock.patch.object(_patch, "_THREAD_ROWS", 1):
            for how in ("inner", "left"):
                for frame in (runs, runs.iloc[::-1], self.orders, runs.head(7)):
                    with self.subTest(how=how, rows=len(frame)):
                        self.same(lambda: frame.merge(self.customers, on="customer_id", how=how))
            none = runs.head(1000)
            self.same(lambda: none.merge(self.customers, on="customer_id"))

    def test_threshold_counts_the_rows_of_both_sides(self):
        mp.configure(min_rows={"numpy_join": len(self.orders) + len(self.customers) + 1})
        try:
            self.same(lambda: self.orders.merge(self.customers, on="customer_id"), natively=0)
            mp.configure(min_rows={"numpy_join": len(self.orders) + len(self.customers)})
            self.same(lambda: self.orders.merge(self.customers, on="customer_id"))
        finally:
            mp.configure(min_rows={"numpy_join": 0})


@unittest.skipUnless(NATIVE, "libmetalarrow is unavailable")
class GroupKeysTest(unittest.TestCase):
    """Group codes for integer keys in a narrow range, by counting (ADR 0012)."""

    def setUp(self):
        mp.install(min_rows=0, strict=True)
        if "numpy_factorize" not in mp.status()["accelerator_hooks"]:
            self.skipTest("no group-key hook for this pandas version")
        mp.reset_stats()

    def tearDown(self):
        mp.uninstall()

    def counted(self):
        return mp.status()["calls"].get("numpy_factorize", {}).get("native", 0)

    def test_sorted_factorize_of_narrow_integer_keys_equals_pandas(self):
        rng = np.random.default_rng(4)
        for dtype in (np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32):
            low = -100 if np.issubdtype(dtype, np.signedinteger) else 0
            values = rng.integers(low, 120, 5000).astype(dtype)
            with self.subTest(dtype=dtype.__name__):
                with mp.disabled():
                    want_codes, want_uniques = pd.factorize(values, sort=True)
                before = self.counted()
                codes, uniques = pd.factorize(values, sort=True)
                np.testing.assert_array_equal(codes, want_codes)
                np.testing.assert_array_equal(uniques, want_uniques)
                self.assertEqual((codes.dtype, uniques.dtype), (want_codes.dtype, want_uniques.dtype))
                self.assertEqual(self.counted(), before + 1)
        ids = rng.integers(10**12, 10**12 + 3000, 4000)
        for container in (pd.Series(ids, name="id"), pd.Index(ids, name="id")):
            with mp.disabled():
                want_codes, want_uniques = container.factorize(sort=True)
            codes, uniques = container.factorize(sort=True)
            np.testing.assert_array_equal(codes, want_codes)
            pd.testing.assert_index_equal(uniques, want_uniques)

    def test_keys_pandas_must_hash_stay_on_pandas(self):
        rng = np.random.default_rng(6)
        n = 2000
        cases = {
            "first-seen order": (rng.integers(0, 50, n), False),
            "wide range": (rng.integers(-2**60, 2**60, n), True),
            "uint64": (rng.integers(0, 50, n).astype(np.uint64), True),
            "float": (rng.integers(0, 50, n).astype(float), True),
            "bool": (rng.random(n) < 0.5, True),
            "text": (rng.choice(["a", "b"], n).astype(object), True),
            "datetime": (np.datetime64("2024-01-01") + rng.integers(0, 50, n).astype("timedelta64[D]"), True),
        }
        for name, (values, sort) in cases.items():
            with self.subTest(name=name):
                with mp.disabled():
                    want_codes, want_uniques = pd.factorize(values, sort=sort)
                codes, uniques = pd.factorize(values, sort=sort)
                np.testing.assert_array_equal(codes, want_codes)
                np.testing.assert_array_equal(uniques, want_uniques)
        self.assertEqual(self.counted(), 0)
        self.assertIn("numpy_factorize: key range too wide", mp.status()["fallback_reasons"])

    def test_group_bys_equal_pandas(self):
        df = default_frame(4000)
        df["id"] = np.random.default_rng(2).integers(500, 900, len(df))
        calls = {
            "sum": lambda: df.groupby("id")[["payload", "i"]].sum(),
            "named": lambda: df.groupby("id").agg(total=("payload", "sum"), mean=("f", "mean"), n=("i", "size")),
            "many": lambda: df.groupby("small")["payload"].agg(["min", "max", "count", "std", "first", "last"]),
            "flat": lambda: df.groupby("id", as_index=False)["payload"].mean(),
            "size": lambda: df.groupby("i").size(),
            "nunique": lambda: df.groupby("id")["small"].nunique(),
            "two keys": lambda: df.groupby(["i", "flag"])["payload"].sum(),
            "key and text": lambda: df.groupby(["id", "label"])["payload"].max(),
            "transform": lambda: df.groupby("id")["payload"].transform("mean"),
            "cumulative": lambda: df.groupby("i")["payload"].cumsum(),
            "rank": lambda: df.groupby("small")["payload"].rank(),
            "unsorted": lambda: df.groupby("id", sort=False)["payload"].sum(),
            "level": lambda: df.set_index("id").groupby(level=0)["payload"].sum(),
            "value_counts": lambda: df["id"].value_counts(sort=False).sort_index(),
        }
        for name, call in calls.items():
            with self.subTest(name=name):
                with mp.disabled():
                    expected = call()
                before = self.counted()
                actual = call()
                if isinstance(expected, pd.DataFrame):
                    pd.testing.assert_frame_equal(actual, expected)
                else:
                    pd.testing.assert_series_equal(actual, expected)
                if name not in ("unsorted", "value_counts"):
                    self.assertGreater(self.counted(), before, f"{name}: the group keys stayed on pandas")

    def test_blocks_of_rows_and_pieces_of_the_value_table_join_up(self):
        rng = np.random.default_rng(8)
        values = rng.integers(-40_000, 40_000, 50_000)
        with mp.disabled():
            want_codes, want_uniques = pd.factorize(values, sort=True)
        # Threads encode the rows in blocks and number the value table in
        # pieces. Small ones put many boundaries inside this key.
        for block, piece in ((1 << 18, 1 << 18), (1000, 1000), (7, 3)):
            with self.subTest(block=block, piece=piece), mock.patch.object(_patch, "_KEY_BLOCK", block), \
                    mock.patch.object(_patch, "_TABLE_PIECE", piece), mock.patch.object(_patch, "_THREAD_ROWS", 1):
                codes, uniques = pd.factorize(values, sort=True)
                np.testing.assert_array_equal(codes, want_codes)
                np.testing.assert_array_equal(uniques, want_uniques)
        # At the real sizes: a value table of several pieces, and an offset key.
        wide = rng.integers(0, 900_000, 600_000) + 10**15
        with mp.disabled():
            want_codes, want_uniques = pd.factorize(wide, sort=True)
        before = self.counted()
        codes, uniques = pd.factorize(wide, sort=True)
        np.testing.assert_array_equal(codes, want_codes)
        np.testing.assert_array_equal(uniques, want_uniques)
        self.assertEqual(self.counted(), before + 1)

    def test_threshold_counts_rows(self):
        values = np.arange(1000)[::-1].copy()
        mp.configure(min_rows={"numpy_factorize": 1001})
        try:
            pd.factorize(values, sort=True)
            self.assertEqual(self.counted(), 0)
            mp.configure(min_rows={"numpy_factorize": 1000})
            pd.factorize(values, sort=True)
            self.assertEqual(self.counted(), 1)
        finally:
            mp.configure(min_rows={"numpy_factorize": 0})


@unittest.skipUnless(NATIVE, "libmetalarrow is unavailable")
class FrontDoorTest(unittest.TestCase):
    def tearDown(self):
        mp.disable()

    def run_python(self, *args, **kwargs):
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [PYTHON_DIR, os.environ.get("PYTHONPATH")])),
                   PYTHONDONTWRITEBYTECODE="1")
        env.update(kwargs.pop("env", {}))
        return subprocess.run([sys.executable, "-B", *args], capture_output=True, text=True, env=env, **kwargs)

    def test_install_and_uninstall_swap_pandas_entry_points(self):
        import pandas.core.frame as frame
        import pandas.core.series as series
        import pandas.core.sorting as sorting

        mp.uninstall()
        self.assertFalse(mp.status()["installed"])
        self.assertEqual(sorting.nargsort.__module__, "pandas.core.sorting")
        mp.install()
        try:
            status = mp.status()
            self.assertTrue(status["installed"] and status["enabled"])
            if "nargsort" not in _patch._installed:
                self.skipTest("no NumPy sort hook available on this pandas version")
            for module in (sorting, frame, series):
                self.assertIs(module.nargsort, _patch._nargsort)
        finally:
            mp.uninstall()
        for module in (sorting, frame, series):
            self.assertEqual(module.nargsort.__module__, "pandas.core.sorting")
            self.assertEqual(module.nargsort.__name__, "nargsort")
        self.assertFalse(mp.status()["enabled"])
        mp.install()  # leave the patches in place for the other test classes

    def test_report_counts_calls_and_names_why_pandas_ran_some(self):
        mp.install(min_rows=0, strict=True)
        mp.reset_stats()
        self.assertIn("it has seen no call it can route", mp.report())
        df = default_frame(500)
        df.sort_values("i")
        df.sort_values(["i", "f"])
        df.sort_values(["i", "label"])
        text = mp.report()
        self.assertIn("accelerator mode is on", text)
        self.assertRegex(text, r"sort, one key +1 ")
        # pandas 3 keeps text in Arrow strings, pandas 2 in object arrays.
        text_type = "object" if df["label"].dtype == object else "large_string"
        self.assertRegex(text, rf"sort, several keys +1 +\d+\.\d+ +1 +\d+\.\d+ +1 x type {text_type}")
        before = mp.status()
        df.sort_values("f")
        since = mp.report(since=before)
        self.assertRegex(since, r"sort, one key +1 ")
        self.assertNotIn("several keys", since)
        self.assertGreater(mp.status()["seconds"]["numpy_argsort"]["native"], 0)
        if {"numpy_join", "numpy_factorize"} <= set(mp.status()["accelerator_hooks"]):
            before = mp.status()
            df.merge(pd.DataFrame({"i": np.arange(-20, 20)[::-1], "rank": np.arange(40)}), on="i")
            df.groupby("i")["payload"].sum()
            df.groupby(df["i"] * 10**12)["payload"].sum()
            since = mp.report(since=before)
            self.assertRegex(since, r"merge key matching +1 ")
            self.assertRegex(since, r"group keys +1 +\d+\.\d+ +1 +\d+\.\d+ +1 x key range too wide")

    def test_python_m_runs_a_script_a_module_and_a_command(self):
        with tempfile.TemporaryDirectory() as folder:
            script = Path(folder, "job.py")
            script.write_text(textwrap.dedent("""
                import sys
                import numpy as np, pandas as pd
                import metal_arrow.pandas as mp
                import helper_beside_the_script
                frame = pd.DataFrame({"k": np.arange(40_000)[::-1].copy(), "v": 1.0})
                assert frame.sort_values("k")["k"].is_monotonic_increasing
                print(__name__, sys.argv[1:], mp.status()["enabled"], sys.path[0] == helper_beside_the_script.HERE)
                sys.exit(3)
            """))
            Path(folder, "helper_beside_the_script.py").write_text("import os\nHERE = os.path.dirname(__file__)\n")
            run = self.run_python("-m", "metal_arrow.pandas", "--report", str(script), "left", "--right",
                                  env={"MA_PANDAS_MIN_ROWS": "0"})
            self.assertEqual(run.returncode, 3, run.stderr)
            self.assertEqual(run.stdout.strip(), "__main__ ['left', '--right'] True True")
            self.assertIn("accelerator mode is on", run.stderr)
            self.assertRegex(run.stderr, r"sort, one key +1 ")

            quiet = self.run_python("-m", "metal_arrow.pandas", str(script))
            self.assertEqual((quiet.returncode, quiet.stderr), (3, ""))
            by_environment = self.run_python("-m", "metal_arrow.pandas", str(script), env={"MA_PANDAS_REPORT": "1"})
            self.assertIn("accelerator mode is on", by_environment.stderr)

            Path(folder, "helper_module.py").write_text(
                "import sys, metal_arrow.pandas as mp\nprint(__name__, sys.argv[1:], mp.status()['enabled'])\n")
            module = self.run_python("-m", "metal_arrow.pandas", "-m", "helper_module", "one", cwd=folder,
                                     env={"PYTHONPATH": os.pathsep.join([PYTHON_DIR, folder])})
            self.assertEqual((module.returncode, module.stdout.strip()), (0, "__main__ ['one'] True"), module.stderr)

            command = self.run_python("-m", "metal_arrow.pandas", "-c",
                                      "import sys, metal_arrow.pandas as mp; print(__name__, sys.argv, mp.status()['enabled'])",
                                      "x")
            self.assertEqual((command.returncode, command.stdout.strip()), (0, "__main__ ['-c', 'x'] True"),
                             command.stderr)

        for bad in ([], ["-m"], ["-c"], ["--report"]):
            usage = self.run_python("-m", "metal_arrow.pandas", *bad)
            self.assertEqual(usage.returncode, 2)
            self.assertTrue(usage.stderr.startswith("usage: python -m metal_arrow.pandas"))
        help_text = self.run_python("-m", "metal_arrow.pandas", "--help")
        self.assertEqual(help_text.returncode, 0)
        self.assertIn("--report", help_text.stdout)

    @unittest.skipUnless(find_spec("IPython"), "IPython is not installed")
    def test_notebook_extension_switches_the_mode_on_and_reports_a_cell(self):
        session = textwrap.dedent("""
            from IPython.core.interactiveshell import InteractiveShell
            import pandas.core.sorting as sorting
            shell = InteractiveShell.instance()
            shell.run_line_magic("load_ext", "metal_arrow.pandas")
            import metal_arrow.pandas as mp
            print("loaded", mp.status()["enabled"], sorting.nargsort.__module__)
            shell.run_cell("import numpy as np, pandas as pd\\nframe = pd.DataFrame({'k': np.arange(50_000)[::-1].copy()})")
            shell.run_cell_magic("metal_arrow.pandas.report", "", "ordered = frame.sort_values('k')")
            print("cell ran", shell.user_ns["ordered"]["k"].is_monotonic_increasing)
            shell.run_line_magic("metal_arrow.pandas.report", "")
            shell.run_line_magic("unload_ext", "metal_arrow.pandas")
            print("unloaded", mp.status()["enabled"], sorting.nargsort.__module__)
        """)
        run = self.run_python("-c", session, env={"MA_PANDAS_MIN_ROWS": "0"})
        self.assertEqual(run.returncode, 0, run.stderr)
        lines = run.stdout.splitlines()
        self.assertEqual(lines[0], "loaded True metal_arrow.pandas._patch")
        self.assertEqual(lines[-1], "unloaded False pandas.core.sorting")
        self.assertIn("cell ran True", lines)
        self.assertEqual(sum("accelerator mode is on" in line for line in lines), 2)
        self.assertEqual(sum(bool(re.match(r"sort, one key +1 ", line)) for line in lines), 2)


if __name__ == "__main__":
    unittest.main()
