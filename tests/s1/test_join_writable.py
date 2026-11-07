"""Private native join outputs remain valid through pandas/NumPy lifetimes."""
import ctypes as c
import gc
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
import metal_arrow as ma
from metal_arrow import _ffi as f, _join
from metal_arrow._context import Context


class WritableJoinTest(unittest.TestCase):
    def setUp(self):
        shared = ma.get_context()
        if not shared.metal or not hasattr(shared.lib, "ma_chunked_inner_gather_i32_writable"):
            self.skipTest("requires native writable Metal join outputs")
        self.context = Context(lib=shared.lib, storage=f.METAL_STORAGE, memory_limit=256 << 20)
        self.addCleanup(self.context.close)
        self.route = patch.object(_join, "get_context", return_value=self.context)
        self.route.start()
        self.addCleanup(self.route.stop)

    def owned(self):
        info = f.MemoryInfo(c.sizeof(f.MemoryInfo), f.RUNTIME_ABI_VERSION)
        self.context.check(self.context.lib.ma_context_memory_info(self.context.handle, c.byref(info)))
        return info.owned_bytes

    @staticmethod
    def frames():
        left = pd.DataFrame({"k": np.array([2, 1, 2, 0], np.int32),
                             "v": np.array([7, 8, 9, 10], np.int32),
                             "cat": pd.Categorical(["b", "a", None, "b"],
                                                   categories=["unused", "a", "b"], ordered=True)})
        right = pd.DataFrame({"k": np.array([2, 0], np.int32),
                              "v": np.array([2.5, -0.0], np.float64),
                              "cat": pd.Categorical(["x", None], categories=["y", "x"], ordered=True)})
        return left, right

    @staticmethod
    def join(left, right):
        return ma.join_unique(left, right, "k", execution="gpu", output="pandas")

    def test_columns_have_independent_lifetimes_and_never_export_arrow(self):
        left, right = self.frames()
        with patch.object(self.context, "export_column", side_effect=AssertionError("immutable Arrow publication")):
            result = self.join(left, right)
        all_owned = self.owned()
        self.assertGreater(all_owned, 0)
        survivor = result["v_x"].to_numpy(copy=False)[1:]
        want = survivor.copy()
        del result
        gc.collect()
        single_owned = self.owned()
        self.assertGreater(single_owned, 0)
        self.assertLess(single_owned, all_owned)
        # New joins can reuse the other columns' allocations but cannot reuse
        # the one still referenced through this sliced NumPy view.
        for _ in range(3):
            self.join(left, right)
        np.testing.assert_array_equal(survivor, want)
        del survivor
        gc.collect()
        self.assertEqual(self.owned(), 0)

    def test_views_and_series_survive_context_close_and_input_deletion(self):
        left, right = self.frames()
        result = self.join(left, right)
        numeric = result["v_y"].to_numpy(copy=False)
        codes = result["cat_y"].array.codes
        series = result["v_x"]
        expected_numeric, expected_codes = numeric.copy(), codes.copy()
        self.context.close()
        del result, left, right
        gc.collect()
        np.testing.assert_array_equal(numeric, expected_numeric)
        np.testing.assert_array_equal(codes, expected_codes)
        series.iloc[0] = 123
        self.assertEqual(series.iloc[0], 123)
        del series, numeric, codes
        gc.collect()  # last native owners release after Context.close()

    def test_writes_do_not_change_inputs_or_another_live_result(self):
        left, right = self.frames()
        left_before, right_before = left.copy(deep=True), right.copy(deep=True)
        first, second = self.join(left, right), self.join(left, right)
        second_before = second.copy(deep=True)
        for name in ("k", "v_x", "v_y"):
            self.assertFalse(np.shares_memory(first[name].to_numpy(copy=False),
                                             second[name].to_numpy(copy=False)))
        first.loc[0, ["k", "v_x", "v_y", "cat_x", "cat_y"]] = [0, 77, 88., "unused", "y"]
        pd.testing.assert_frame_equal(left, left_before, check_exact=True)
        pd.testing.assert_frame_equal(right, right_before, check_exact=True)
        pd.testing.assert_frame_equal(second, second_before, check_exact=True)
        self.assertEqual(first.loc[0, "v_x"], 77)
        self.assertEqual(first.loc[0, "cat_y"], "y")

    def test_live_result_survives_weakref_atexit_sweep(self):
        # Put weakref's exit sweep before the user callback deliberately:
        # callback-registration order elsewhere in an application must not
        # free output storage while a global pandas result is still live.
        script = textwrap.dedent("""
            import atexit
            import ctypes as c
            import os
            import weakref
            import numpy as np
            import pandas as pd
            import metal_arrow as ma
            from metal_arrow import _ffi as f

            context = ma.get_context()
            assert context.metal
            assert hasattr(context.lib, 'ma_chunked_inner_gather_i32_writable')

            def user_exit_callback():
                try:
                    info = f.MemoryInfo(c.sizeof(f.MemoryInfo), f.RUNTIME_ABI_VERSION)
                    context.check(context.lib.ma_context_memory_info(context.handle, c.byref(info)))
                    assert info.owned_bytes > 0, 'live output leases were finalized by atexit'
                    np.testing.assert_array_equal(result.v.to_numpy(), [7, 9, 10])
                    np.testing.assert_array_equal(result.cat.array.codes, [1, 1, -1])
                    result.loc[0, ['v', 'cat']] = [77, 'unused']
                    assert result.loc[0, 'v'] == 77
                    print('live-output-atexit-ok', flush=True)
                except BaseException:
                    import traceback
                    traceback.print_exc()
                    os._exit(17)

            atexit.register(user_exit_callback)
            left = pd.DataFrame({'k': np.array([2, 1, 2, 0], np.int32),
                                 'v': np.array([7, 8, 9, 10], np.int32)})
            right = pd.DataFrame({'k': np.array([2, 0], np.int32),
                                  'cat': pd.Categorical(['x', None], categories=['unused', 'x'])})
            result = ma.join_unique(left, right, 'k', execution='gpu', output='pandas')
            atexit.unregister(weakref.finalize._exitfunc)
            atexit.register(weakref.finalize._exitfunc)
        """)
        environment = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2] / "python"),
                           MA_LIBRARY=str(Path(self.context.lib._name).resolve()))
        result = subprocess.run([sys.executable, "-B", "-c", script], env=environment,
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("live-output-atexit-ok", result.stdout)

    def test_python_materialization_failure_releases_every_output(self):
        left, right = self.frames()
        original = _join._writable_numpy
        calls = 0

        def fail_after_first(*args):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise MemoryError("injected Python output allocation failure")
            return original(*args)

        with patch.object(_join, "_writable_numpy", side_effect=fail_after_first):
            with self.assertRaisesRegex(MemoryError, "injected Python"):
                self.join(left, right)
        gc.collect()
        self.assertEqual(calls, 2)
        self.assertEqual(self.owned(), 0)
        result = self.join(left, right)
        self.assertEqual(len(result), 3)

    def test_malformed_selected_categories_still_raise_and_cleanup(self):
        left = pd.DataFrame({"k": np.array([1], np.int32)})
        for invalid in (-2, 7):
            right = pd.DataFrame({"k": np.array([1, 2], np.int32),
                                  "cat": pd.Categorical.from_codes(np.array([invalid, 0], np.int8),
                                                                    categories=["valid"], validate=False)})
            with self.assertRaisesRegex(ValueError, "codes need to be between"):
                self.join(left, right)
            gc.collect()
            self.assertEqual(self.owned(), 0)
            # Validation applies to gathered rows, just like the old path;
            # an invalid payload in an unmatched right row is never exposed.
            result = self.join(left.assign(k=np.int32(2)), right)
            self.assertEqual(result["cat"].tolist(), ["valid"])
            del result
            gc.collect()
            self.assertEqual(self.owned(), 0)

    def test_empty_outputs_release_all_native_leases(self):
        left, right = self.frames()
        for a, b in ((left.iloc[:0], right), (left, right.iloc[:0]), (left.assign(k=left.k + 10), right)):
            result = self.join(a, b)
            self.assertEqual(len(result), 0)
            self.assertEqual(result["v_x"].dtype, np.dtype("int32"))
            self.assertEqual(result["cat_y"].dtype, right["cat"].dtype)
            self.assertEqual(self.owned(), 0)

    def test_old_library_surface_uses_immutable_copy_fallback(self):
        native = self.context.lib

        class OldSurface:
            def __getattr__(self, name):
                if name == "ma_chunked_inner_gather_i32_writable":
                    raise AttributeError(name)
                return getattr(native, name)

        self.context.lib = OldSurface()
        left, right = self.frames()
        original = self.context.export_column
        with patch.object(self.context, "export_column", wraps=original) as exports:
            result = self.join(left, right)
        self.assertEqual(exports.call_count, len(result.columns))
        self.assertEqual(self.owned(), 0)
        result.loc[0, ["v_x", "v_y", "cat_y"]] = [77, 88., "y"]
        self.assertEqual(left.loc[0, "v"], 7)
        self.assertEqual(right.loc[0, "v"], 2.5)


if __name__ == "__main__":
    unittest.main()
