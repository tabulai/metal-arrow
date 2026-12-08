"""Accelerator mode where the 2026-11-28 review found it fragile: wide frames,
interpreter shutdown, a library that cannot load, names bound before
uninstall(), disabled() in several threads, the runner, thresholds on chips
nobody measured, fork and invalid settings.

    PYTHONPATH=python python3 -B -m unittest discover -s tests/pandas -v
"""
import asyncio
import json
import os
import signal
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

PYTHON_DIR = str(Path(__file__).resolve().parents[2] / "python")
sys.path.insert(0, PYTHON_DIR)

import metal_arrow.pandas as mp  # noqa: E402
from metal_arrow._context import get_context  # noqa: E402
from metal_arrow.pandas import _patch, _routing  # noqa: E402

try:
    get_context()
    NATIVE = True
except OSError:
    NATIVE = False


def run_python(*args, env=None, **kwargs):
    environment = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [PYTHON_DIR, os.environ.get("PYTHONPATH")])),
                       PYTHONDONTWRITEBYTECODE="1")
    environment.pop("MA_PANDAS_MIN_ROWS", None)
    environment.update(env or {})
    return subprocess.run([sys.executable, "-B", *args], capture_output=True, text=True, env=environment,
                          timeout=120, **kwargs)


def assert_same(test, actual, expected):
    if isinstance(expected, pd.DataFrame):
        pd.testing.assert_frame_equal(actual, expected)
        for (_, got), (_, want) in zip(actual.items(), expected.items()):
            test.assertEqual(got.dtype, want.dtype)
    elif isinstance(expected, pd.Series):
        pd.testing.assert_series_equal(actual, expected)
    elif isinstance(expected, tuple):
        test.assertEqual(len(actual), len(expected))
        for got, want in zip(actual, expected):
            assert_same(test, got, want)
    elif expected is None:
        test.assertIsNone(actual)
    else:
        np.testing.assert_array_equal(actual, expected)
        test.assertEqual(np.asarray(actual).dtype, np.asarray(expected).dtype)


def native_calls(op):
    return mp.status()["calls"].get(op, {}).get("native", 0)


@unittest.skipUnless(NATIVE, "libmetalarrow is unavailable")
class WideGatherTest(unittest.TestCase):
    """A gather splits into at most one tile per thread, whatever the block's shape."""

    def setUp(self):
        mp.install(min_rows=0, strict=True)
        if "numpy_take" not in mp.status()["accelerator_hooks"]:
            self.skipTest("no gather hook for this pandas version")
        mp.reset_stats()

    def tearDown(self):
        mp.uninstall()

    def test_tiles_are_few_large_and_cover_the_block_once(self):
        workers = _patch._gather_workers()
        shapes = [(300, 2000, False), (64, 10_000, False), (100_000, 10, False), (16_777_216, 5, False),
                  (1_000_000, 1, False), (20_000, 50, False), (5000, 200, True), (64, 10_000, True),
                  (1000, 1000, True), (100, 1, False)]
        for count, columns, transposed in shapes:
            with self.subTest(count=count, columns=columns, transposed=transposed):
                tiles = _patch._gather_tiles(count, columns, transposed)
                work = count * (min(columns, _patch._ROW_WEIGHT) if transposed else columns)
                if work < 2 * _patch._GATHER_TASK:
                    self.assertIsNone(tiles)
                    continue
                self.assertGreaterEqual(len(tiles), 2)
                self.assertLessEqual(len(tiles), min(workers, work // _patch._GATHER_TASK))
                bands = sorted({band for band, _ in tiles})
                spans = sorted({span for _, span in tiles})
                self.assertEqual(len(tiles), len(bands) * len(spans))
                for parts, total in ((bands, columns), (spans, count)):
                    self.assertEqual(parts[0][0], 0)
                    self.assertEqual(parts[-1][1], total)
                    self.assertTrue(all(left[1] == right[0] for left, right in zip(parts, parts[1:])))
                if transposed:
                    self.assertEqual(bands, [(0, columns)])

    def test_a_wide_frame_hands_the_pool_one_task_per_thread_at_most(self):
        # Before, a gather handed the pool one task per column per slice of the
        # positions: 30,015 for 300 rows of 2,000 columns.
        rng = np.random.default_rng(3)
        pool = _patch._pool()
        submitted = []
        submit = pool.submit

        def counting(work, *args, **kwargs):
            submitted.append(work)
            return submit(work, *args, **kwargs)

        with mock.patch.object(pool, "submit", counting):
            for rows, columns in ((300, 2000), (64, 10_000), (100_000, 10), (1_000_000, 1)):
                with self.subTest(rows=rows, columns=columns):
                    frame = pd.DataFrame({f"c{i}": rng.normal(size=rows) for i in range(columns)})
                    positions = rng.permutation(rows)
                    with mp.disabled():
                        expected = frame.iloc[positions]
                    submitted.clear()
                    before = native_calls("numpy_take")
                    assert_same(self, frame.iloc[positions], expected)
                    self.assertEqual(native_calls("numpy_take"), before + 1)
                    # The tiles, and the threads that look for missing positions in long gathers.
                    self.assertLessEqual(len(submitted), 2 * _patch._gather_workers())

    def test_tiles_of_every_layout_and_fill_join_up(self):
        # Tiny tiles put many boundaries inside small blocks: bands of several
        # columns, bands of one, spans of positions and the transposed layout.
        rng = np.random.default_rng(11)
        n = 900
        positions = rng.integers(0, n, 1300)
        missing = np.where(rng.random(1300) < 0.1, n + 5, positions)
        frames = {
            "float C": pd.DataFrame({f"c{i}": rng.normal(size=n) for i in range(7)}),
            "int C": pd.DataFrame({f"c{i}": rng.integers(-50, 50, n) for i in range(7)}),
            "int8 C": pd.DataFrame({f"c{i}": rng.integers(-50, 50, n).astype(np.int8) for i in range(3)}),
            "bool C": pd.DataFrame({f"c{i}": rng.random(n) < 0.5 for i in range(3)}),
            "dates C": pd.DataFrame({f"c{i}": pd.Timestamp("2024-01-01")
                                     + pd.to_timedelta(rng.integers(0, 99, n), unit="h") for i in range(4)}),
            "float F": pd.DataFrame(rng.normal(size=(n, 6)), copy=False),
            "strided": pd.DataFrame({f"c{i}": rng.normal(size=n) for i in range(8)}).iloc[:, ::2],
            "one column": pd.DataFrame({"a": rng.integers(0, 9, n)}),
        }
        for task, span in ((1, 7), (1, 1 << 12), (500, 50)):
            with mock.patch.object(_patch, "_GATHER_TASK", task), mock.patch.object(_patch, "_GATHER_SPAN", span), \
                    mock.patch.object(_patch, "_FILL_ROWS", 1), mock.patch.object(_patch, "_FILL_SPAN", span):
                for name, frame in frames.items():
                    for label, call in (("iloc", lambda: frame.iloc[positions]),
                                        ("reindex", lambda: frame.reindex(missing)),
                                        ("reindex with fill", lambda: frame.reindex(missing, fill_value=3)),
                                        ("series", lambda: frame.iloc[:, 0].reindex(missing))):
                        with self.subTest(task=task, span=span, frame=name, call=label):
                            with mp.disabled():
                                expected = call()
                            assert_same(self, call(), expected)
        reasons = mp.status()["fallback_reasons"]
        self.assertIn("numpy_take: missing positions fill to object", reasons)  # Booleans with NaN
        self.assertFalse(any("native error" in reason for reason in reasons), reasons)

    def test_fills_that_change_the_dtype_run_row_by_row(self):
        # pandas' two-dimensional kernel for int64 -> float64 holds the interpreter
        # lock, so each thread fills its rows with the one-dimensional kernel.
        self.enterContext(mock.patch.object(_patch, "_FILL_ROWS", 1000))
        self.enterContext(mock.patch.object(_patch, "_FILL_SPAN", 2000))
        rng = np.random.default_rng(12)
        n = 9000
        frame = pd.DataFrame({f"c{i}": rng.integers(0, 1000, n) for i in range(12)})
        missing = np.where(rng.random(n) < 0.05, n + 1, rng.permutation(n))
        kernels = []
        lookup = _patch._take_kernel

        def recording(ndim, *args, **kwargs):
            kernel = lookup(ndim, *args, **kwargs)

            def run(*call_args):
                kernels.append(ndim)
                return kernel(*call_args)

            return run

        with mock.patch.object(_patch, "_GATHER_TASK", 1000), mock.patch.object(_patch, "_take_kernel", recording):
            with mp.disabled():
                expected = frame.reindex(missing)
            before = native_calls("numpy_take")
            result = frame.reindex(missing)
        assert_same(self, result, expected)
        self.assertEqual(result["c0"].dtype, np.float64)
        self.assertEqual(native_calls("numpy_take"), before + 1)
        self.assertEqual(set(kernels), {1})
        # Short blocks, transposed blocks and promotions pandas does not run with
        # a kernel of its own stay on pandas' single call.
        short = frame.head(300)
        transposed = pd.DataFrame(rng.integers(0, 9, (n, 3)), copy=False)
        unsigned = pd.DataFrame({"u": rng.integers(0, 9, n).astype(np.uint64)})
        cases = {
            "short": (lambda: short.reindex(np.r_[np.arange(300), [999]]), "int64 into float64"),
            "transposed": (lambda: transposed.reindex(missing), "int64 into float64"),
            "uint64": (lambda: unsigned.reindex(missing), "uint64 into float64"),
        }
        with mock.patch.object(_patch, "_GATHER_TASK", 1):
            for name, (call, turn) in cases.items():
                with self.subTest(name=name):
                    with mp.disabled():
                        expected = call()
                    assert_same(self, call(), expected)
                    self.assertIn(f"numpy_take: missing positions turn {turn}", mp.status()["fallback_reasons"])

    def test_gathers_too_small_to_split_stay_on_pandas(self):
        frame = pd.DataFrame({"a": np.arange(5000.0), "b": np.arange(5000.0)})
        positions = np.arange(5000)[::-1].copy()
        with mp.disabled():
            expected = frame.iloc[positions]
        assert_same(self, frame.iloc[positions], expected)
        self.assertEqual(native_calls("numpy_take"), 0)
        self.assertIn("numpy_take: too small to split between threads", mp.status()["fallback_reasons"])


@unittest.skipUnless(NATIVE, "libmetalarrow is unavailable")
class ShutdownTest(unittest.TestCase):
    """When the thread pool takes no more work, as at interpreter shutdown, pandas runs the call."""

    def setUp(self):
        mp.install(min_rows=0, strict=True)
        if not {"numpy_take", "numpy_join", "numpy_factorize"} <= set(mp.status()["accelerator_hooks"]):
            self.skipTest("no accelerator hooks for this pandas version")
        for name, value in (("_GATHER_TASK", 1), ("_THREAD_ROWS", 1)):
            self.enterContext(mock.patch.object(_patch, name, value))
        mp.reset_stats()

    def tearDown(self):
        _patch._forget_pool()
        mp.uninstall()

    def test_a_pool_that_was_shut_down_sends_every_hook_to_pandas_even_in_strict_mode(self):
        rng = np.random.default_rng(4)
        frame = pd.DataFrame({"k": rng.integers(0, 300, 5000), "v": rng.normal(size=5000)})
        right = pd.DataFrame({"k": rng.permutation(400)[:250], "w": rng.normal(size=250)})
        positions = rng.permutation(5000)
        calls = {
            "iloc": lambda: frame.iloc[positions],
            "groupby": lambda: frame.groupby("k")["v"].sum(),
            "inner merge": lambda: frame.merge(right, on="k"),
            "left merge": lambda: frame.merge(right, on="k", how="left"),
            "factorize": lambda: pd.factorize(frame["k"].to_numpy(), sort=True),
        }
        expected = {}
        with mp.disabled():
            for name, call in calls.items():
                expected[name] = call()
        _patch._pool().shutdown()
        for name, call in calls.items():
            with self.subTest(name=name):
                assert_same(self, call(), expected[name])
        reasons = mp.status()["fallback_reasons"]
        for op in ("numpy_take", "numpy_join", "numpy_factorize"):
            self.assertIn(f"{op}: thread pool shut down", reasons)
        self.assertEqual(sum(native_calls(op) for op in ("numpy_take", "numpy_join", "numpy_factorize")), 0)

    def test_threads_still_running_and_atexit_handlers_at_shutdown(self):
        script = textwrap.dedent("""
            import atexit, threading, time
            import numpy as np, pandas as pd
            import metal_arrow.pandas as mp
            from metal_arrow.pandas import _patch
            mp.install(min_rows=0)
            _patch._GATHER_TASK = _patch._THREAD_ROWS = 1
            rng = np.random.default_rng(0)
            frame = pd.DataFrame({"k": rng.integers(0, 50, 3000), "v": rng.normal(size=3000)})
            right = pd.DataFrame({"k": rng.permutation(80)[:40], "w": np.arange(40)})
            positions = rng.permutation(3000)
            calls = [lambda: frame.iloc[positions], lambda: frame.groupby("k")["v"].sum(),
                     lambda: frame.merge(right, on="k"), lambda: frame.merge(right, on="k", how="left")]
            with mp.disabled():
                expected = [call() for call in calls]
            calls[0]()  # the pool's threads exist from here on

            def check(where):
                for call, want in zip(calls, expected):
                    got = call()
                    assert got.equals(want), where
                closed = sorted(r.split(":")[0] for r in mp.status()["fallback_reasons"] if r.endswith("shut down"))
                print(where, "ok", closed, flush=True)

            def late():
                time.sleep(0.5)  # the main thread has ended by now
                check("thread")

            threading.Thread(target=late).start()
            atexit.register(check, "atexit")
        """)
        run = run_python("-c", script)
        self.assertEqual(run.returncode, 0, run.stderr)
        lines = run.stdout.splitlines()
        self.assertEqual(lines, ["thread ok ['numpy_factorize', 'numpy_join', 'numpy_take']",
                                 "atexit ok ['numpy_factorize', 'numpy_join', 'numpy_take']"], run.stderr)


class UnloadableLibraryTest(unittest.TestCase):
    def test_merges_fall_back_like_the_other_hooks_unless_strict(self):
        script = textwrap.dedent("""
            import sys
            import numpy as np, pandas as pd
            import metal_arrow.pandas as mp
            mp.install(min_rows=0, strict="--strict" in sys.argv)
            frame = pd.DataFrame({"k": np.arange(400) % 90, "v": np.arange(400.0)})
            right = pd.DataFrame({"k": np.arange(60)[::-1].copy(), "w": np.arange(60)})
            with mp.disabled():
                inner, left = frame.merge(right, on="k"), frame.merge(right, on="k", how="left")
                ordered = frame.sort_values("v", ascending=False)
            try:
                assert frame.merge(right, on="k").equals(inner) and frame.merge(right, on="k", how="left").equals(left)
                assert frame.sort_values("v", ascending=False).equals(ordered)
            except OSError as error:
                print("raised", type(error).__name__)
            else:
                reasons = mp.status()["fallback_reasons"]
                print("merged", mp.status()["accelerator_hooks"],
                      sorted(r.split(":")[0] for r in reasons if "native error: " in r))
        """)
        missing = {"MA_LIBRARY": str(Path(tempfile.gettempdir(), "no-such-dir", "libmetalarrow.dylib"))}
        run = run_python("-c", script, env=missing)
        self.assertEqual(run.returncode, 0, run.stderr)
        hooks = ("['numpy_take', 'numpy_join', 'numpy_factorize', 'numpy_groupby_agg', 'numpy_group_compress']"
                 if pd.__version__.startswith("3.0.") else "[]")
        joined = ["numpy_join"] if pd.__version__.startswith("3.0.") else []
        self.assertEqual(run.stdout.strip(), f"merged {hooks} {sorted(joined + ['numpy_argsort'])}")
        strict = run_python("-c", script, "--strict", env=missing)
        self.assertEqual((strict.returncode, strict.stdout.strip()), (0, "raised OSError"), strict.stderr)


@unittest.skipUnless(NATIVE, "libmetalarrow is unavailable")
class UninstallTest(unittest.TestCase):
    def tearDown(self):
        mp.uninstall()

    def test_names_bound_while_installed_run_pandas_after_uninstall(self):
        import pandas.core.array_algos.take as take
        import pandas.core.reshape.merge as merge
        import pandas.core.sorting as sorting
        from pandas.core.arrays.arrow.array import ArrowExtensionArray

        mp.install(min_rows=0)
        bound = {"factorize": pd.factorize, "nargsort": sorting.nargsort, "lexsort_indexer": sorting.lexsort_indexer,
                 "take": ArrowExtensionArray.take, "argsort": ArrowExtensionArray.argsort,
                 "get_join_indexers": merge.get_join_indexers, "_take_nd_ndarray": take._take_nd_ndarray}
        mp.uninstall()
        self.assertFalse(mp.status()["installed"])
        arrow = pd.array([3, 1, 2], dtype="int64[pyarrow]")
        arguments = {
            "factorize": ((np.array([30, 10, 30, 20]),), {"sort": True}),
            "nargsort": ((np.array([3, 1, 2]),), {}),
            "lexsort_indexer": (([np.array([2, 1, 2]), np.array([1, 1, 0])],), {}),
            "take": ((arrow, [2, 0]), {}),
            "argsort": ((arrow,), {}),
            "get_join_indexers": (([np.array([5, 6, 7])], [np.array([7, 5])]), {"how": "left"}),
            "_take_nd_ndarray": ((np.arange(5.0), np.array([4, -1, 0], dtype=np.intp), 0, np.nan, True), {}),
        }
        restored = {"factorize": pd.factorize, "nargsort": sorting.nargsort, "lexsort_indexer": sorting.lexsort_indexer,
                    "take": ArrowExtensionArray.take, "argsort": ArrowExtensionArray.argsort,
                    "get_join_indexers": merge.get_join_indexers, "_take_nd_ndarray": take._take_nd_ndarray}
        for name, function in bound.items():
            args, kwargs = arguments[name]
            with self.subTest(name=name):
                assert_same(self, function(*args, **kwargs), restored[name](*args, **kwargs))
        # enable() brings back the five entry points but not the accelerator
        # hooks, so the names bound to those stay on pandas.
        mp.enable(min_rows=0)
        mp.reset_stats()
        for name in ("factorize", "get_join_indexers", "_take_nd_ndarray"):
            args, kwargs = arguments[name]
            assert_same(self, bound[name](*args, **kwargs), restored[name](*args, **kwargs))
        self.assertEqual(sum(native_calls(op) for op in _routing.ACCELERATOR_OPERATIONS), 0)

    def test_enable_does_not_remove_hooks_that_install_put_in_place(self):
        mp.install()
        hooks = mp.status()["accelerator_hooks"]
        mp.disable()
        mp.enable()
        self.assertEqual(mp.status()["accelerator_hooks"], hooks)
        mp.uninstall()
        mp.enable()
        self.assertEqual(mp.status()["accelerator_hooks"], [])


@unittest.skipUnless(NATIVE, "libmetalarrow is unavailable")
class DisabledTest(unittest.TestCase):
    """disabled() covers the thread, or asyncio task, that opens it."""

    def setUp(self):
        mp.install(min_rows=0, strict=True)
        if "nargsort" not in _patch._installed:
            self.skipTest("no NumPy sort hook available on this pandas version")
        mp.reset_stats()

    def tearDown(self):
        mp.uninstall()

    def test_blocks_in_two_threads_overlap_and_end_in_any_order(self):
        values = pd.Series(np.arange(1000)[::-1].copy())
        a_in, b_in, a_out = threading.Event(), threading.Event(), threading.Event()
        seen = {}

        def first():
            with mp.disabled():
                a_in.set()
                b_in.wait()
                seen["A inside"] = mp.status()["enabled"]
            a_out.set()

        def second():
            a_in.wait()
            with mp.disabled():
                b_in.set()
                a_out.wait()
                seen["B inside after A left"] = mp.status()["enabled"]
                before = native_calls("numpy_argsort")
                values.sort_values()
                seen["B sorted natively"] = native_calls("numpy_argsort") > before

        threads = [threading.Thread(target=first), threading.Thread(target=second)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(seen, {"A inside": False, "B inside after A left": False, "B sorted natively": False})
        self.assertTrue(mp.status()["enabled"])
        values.sort_values()
        self.assertEqual(native_calls("numpy_argsort"), 1)

    @unittest.skipIf(getattr(sys.flags, "thread_inherit_context", False),
                     "new threads start in the context of the thread that starts them")
    def test_other_threads_keep_routing(self):
        values = pd.Series(np.arange(1000)[::-1].copy())
        with mp.disabled():
            self.assertFalse(mp.status()["enabled"])
            worker = threading.Thread(target=values.sort_values)
            worker.start()
            worker.join()
            self.assertEqual(native_calls("numpy_argsort"), 1)
            values.sort_values()
        self.assertEqual(native_calls("numpy_argsort"), 1)
        self.assertIn("numpy_argsort: disabled", mp.status()["fallback_reasons"])

    def test_asyncio_tasks_each_have_their_own_block(self):
        async def task(disable, entered, other_entered, seen, name):
            if disable:
                with mp.disabled():
                    entered.set()
                    await other_entered.wait()
                    seen[name] = mp.status()["enabled"]
            else:
                entered.set()
                await other_entered.wait()
                seen[name] = mp.status()["enabled"]

        async def main():
            seen = {}
            one, two = asyncio.Event(), asyncio.Event()
            await asyncio.gather(task(True, one, two, seen, "disabled task"), task(False, two, one, seen, "other task"))
            return seen

        self.assertEqual(asyncio.run(main()), {"disabled task": False, "other task": True})
        self.assertTrue(mp.status()["enabled"])


@unittest.skipUnless(NATIVE, "libmetalarrow is unavailable")
class RunnerTest(unittest.TestCase):
    """python -m metal_arrow.pandas runs a program as python itself does."""

    def runner(self, *args, **kwargs):
        return run_python("-m", "metal_arrow.pandas", *args, **kwargs)

    def test_a_script_given_by_a_relative_path_sees_an_absolute_file(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "data.txt").write_text("beside the script\n")
            Path(folder, "job.py").write_text(textwrap.dedent("""
                import os, sys
                here = os.path.dirname(__file__)
                os.chdir(os.sep)
                print(os.path.isabs(__file__), sys.argv[0], open(os.path.join(here, "data.txt")).read().strip())
            """))
            plain = run_python("job.py", cwd=folder)
            run = self.runner("job.py", cwd=folder)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.stdout, plain.stdout)
        self.assertEqual(run.stdout.strip(), "True job.py beside the script")

    def test_classes_of_the_program_pickle_after_its_last_line(self):
        program = textwrap.dedent("""
            import atexit, pickle, sys, threading, time
            class Point:
                def __init__(self, x):
                    self.x = x
            def roundtrip(where):
                print(where, pickle.loads(pickle.dumps(Point(3))).x, sys.modules["__main__"].Point is Point, flush=True)
            roundtrip("main")
            def late():
                time.sleep(0.3)
                roundtrip("thread")
            threading.Thread(target=late).start()
            atexit.register(roundtrip, "atexit")
        """)
        expected = "main 3 True\nthread 3 True\natexit 3 True\n"
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "job.py").write_text(program)
            Path(folder, "job_module.py").write_text(program)
            modes = {"command": ["-c", program], "script": [str(Path(folder, "job.py"))],
                     "module": ["-m", "job_module"], "standard input": ["-"]}
            for mode, args in modes.items():
                with self.subTest(mode=mode):
                    stdin = program if args == ["-"] else None
                    run = self.runner(*args, cwd=folder, input=stdin)
                    self.assertEqual((run.returncode, run.stdout), (0, expected), run.stderr)

    def test_standard_input_command_directory_and_missing_file(self):
        show = "import sys; print(__name__, sys.argv, repr(sys.path[0]), globals().get('__file__'))"
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "app").mkdir()
            Path(folder, "app", "__main__.py").write_text(
                "import os, sys\nprint(__file__ == os.path.abspath(os.path.join('app', '__main__.py')), sys.argv,"
                " sys.path[0] == os.path.abspath('app'))\n")
            cases = {
                "stdin": (["-", "p", "q"], show),
                "command": (["-c", show, "x"], None),
                "directory": (["app", "d"], None),
            }
            for name, (args, stdin) in cases.items():
                with self.subTest(name=name):
                    plain = run_python(*args, cwd=folder, input=stdin)
                    run = self.runner(*args, cwd=folder, input=stdin)
                    self.assertEqual((run.returncode, run.stdout), (plain.returncode, plain.stdout), run.stderr)
            missing = self.runner("no_such_script.py", cwd=folder)
        self.assertEqual(missing.returncode, 2)
        self.assertIn("can't open file", missing.stderr)
        self.assertIn("no_such_script.py", missing.stderr)


class ThresholdTest(unittest.TestCase):
    def config_for(self, chip, **environment):
        with mock.patch.object(_routing, "_chip", return_value=chip), mock.patch.dict(os.environ, clear=False):
            os.environ.pop("MA_PANDAS_MIN_ROWS", None)
            os.environ.pop("MA_PANDAS_EXECUTION", None)
            os.environ.update(environment)
            return _routing.Config()

    def test_unmeasured_chips_use_the_highest_threshold_any_measured_chip_needed(self):
        measured = json.loads(Path(_routing.__file__).with_name("thresholds.json").read_text())
        for op, default in _routing.DEFAULT_MIN_ROWS.items():
            with self.subTest(op=op):
                self.assertGreaterEqual(default, max(chip.get(op, 0) for chip in measured.values()))
        self.assertEqual(_routing.DEFAULT_MIN_ROWS["filter"], _routing.NEVER)
        # The Arrow-backed argsort was up to 20 times slower than PyArrow's on the
        # M1 Ultra below about 4 million rows.
        self.assertGreaterEqual(_routing.DEFAULT_MIN_ROWS["argsort"], 1 << 22)
        self.assertEqual(self.config_for("Apple M0 Unmeasured").min_rows, _routing.DEFAULT_MIN_ROWS)
        for chip, thresholds in measured.items():
            self.assertEqual(self.config_for(chip).min_rows, {**_routing.DEFAULT_MIN_ROWS, **thresholds})

    def test_environment_variables_are_checked(self):
        cases = {"0": 0, "1000000": 1_000_000, "1_000": 1000, " 1e6 ": 1_000_000, "2.0e5": 200_000}
        for text, rows in cases.items():
            with self.subTest(text=text), warnings.catch_warnings():
                warnings.simplefilter("error")
                config = self.config_for("Apple M0 Unmeasured", MA_PANDAS_MIN_ROWS=text)
                self.assertEqual(set(config.min_rows.values()), {rows})
        for text in ("1M", "-5", "1.5", "inf", "nan", "ten"):
            with self.subTest(text=text):
                with self.assertWarnsRegex(RuntimeWarning, "MA_PANDAS_MIN_ROWS"):
                    config = self.config_for("Apple M0 Unmeasured", MA_PANDAS_MIN_ROWS=text)
                self.assertEqual(config.min_rows, _routing.DEFAULT_MIN_ROWS)
        with self.assertWarnsRegex(RuntimeWarning, "MA_PANDAS_EXECUTION"):
            self.assertIsNone(self.config_for("Apple M0 Unmeasured", MA_PANDAS_EXECUTION="tpu").execution)
        self.assertEqual(self.config_for("Apple M0 Unmeasured", MA_PANDAS_EXECUTION="CPU").execution,
                         _routing.EXECUTIONS["cpu"])


class ConfigureTest(unittest.TestCase):
    def setUp(self):
        self.saved = (dict(_routing.config.min_rows), set(_routing.config.operations), _routing.config.execution)

    def tearDown(self):
        _routing.config.min_rows, _routing.config.operations, _routing.config.execution = self.saved

    def test_invalid_settings_raise_before_anything_changes(self):
        before = (dict(_routing.config.min_rows), set(_routing.config.operations), _routing.config.execution)
        cases = [
            (ValueError, dict(min_rows={"numpy_sort": 0})),
            (ValueError, dict(min_rows={"numpy_take": -1})),
            (TypeError, dict(min_rows={"numpy_take": 1.5})),
            (ValueError, dict(min_rows=-1)),
            (TypeError, dict(min_rows=2.5)),
            (TypeError, dict(min_rows=True)),
            (TypeError, dict(min_rows="1000")),
            (ValueError, dict(operations=["numpy_take", "numpy_sort"])),
            (TypeError, dict(operations="numpy_take")),
            (ValueError, dict(execution="gpux")),
            (ValueError, dict(operations=["take"], min_rows=0, execution="metal")),
        ]
        for error, arguments in cases:
            with self.subTest(arguments=arguments), self.assertRaises(error):
                mp.configure(**arguments)
            self.assertEqual((dict(_routing.config.min_rows), set(_routing.config.operations),
                              _routing.config.execution), before)

    def test_valid_settings(self):
        mp.configure(min_rows=np.int64(1234))
        self.assertEqual(set(_routing.config.min_rows.values()), {1234})
        mp.configure(min_rows={"numpy_take": np.uint32(7), "take": 0}, execution="cpu", operations=("take",))
        self.assertEqual((_routing.config.min_rows["numpy_take"], _routing.config.min_rows["take"]), (7, 0))
        self.assertEqual(_routing.config.operations, {"take"})


@unittest.skipUnless(hasattr(os, "fork"), "needs os.fork")
class ForkTest(unittest.TestCase):
    def test_a_child_forked_while_another_thread_held_the_locks_can_take_them(self):
        held, release = threading.Event(), threading.Event()

        def hold():
            with _routing._stats_lock, _patch._install_lock:
                held.set()
                release.wait()

        holder = threading.Thread(target=hold)
        holder.start()
        held.wait()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)  # forking a process that has threads
                pid = os.fork()
            if pid == 0:  # pragma: no cover - the child
                try:
                    _routing.record("numpy_take", "fallback", "forked")
                    _routing.snapshot()
                    with _patch._install_lock:
                        pass
                    _patch._forget_pool()
                finally:
                    os._exit(0)
            deadline = time.monotonic() + 20
            while True:
                done, status = os.waitpid(pid, os.WNOHANG)
                if done:
                    break
                if time.monotonic() > deadline:
                    os.kill(pid, signal.SIGKILL)
                    os.waitpid(pid, 0)
                    self.fail("the forked child waited for a lock that no thread of it holds")
                time.sleep(0.01)
            self.assertEqual(os.waitstatus_to_exitcode(status), 0)
        finally:
            release.set()
            holder.join()


if __name__ == "__main__":
    unittest.main()
