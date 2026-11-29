"""Forked children: fork after import, after the first native call and during
first context creation, with os.fork and the multiprocessing fork pools.

A child of a process that forked without exec never initializes Metal and
never runs native work on libdispatch, so it gets a CPU-storage context whose
results must equal NumPy's. Inherited contexts fail with MA_ESTATE, and locks
another thread held at fork must not block the child. Every scenario runs in
a fresh interpreter, so the parent's import and load state is exactly what the
scenario says, and each child has an alarm: a hang fails instead of stalling.
Run against the CPU-only library with MA_LIBRARY=.build/cpu-only/libmetalarrow.dylib.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import unittest

ROOT = Path(__file__).resolve().parents[2]
ESTATE, ENOTSUP = 7, 2

PRELUDE = r'''
import json, os, signal, sys, threading, warnings
# CPython warns that forking a multithreaded process may deadlock the child.
warnings.simplefilter("ignore", DeprecationWarning)
import numpy as np
import pyarrow as pa
import metal_arrow as ma
from metal_arrow import _context, _native


def run_child(body):
    """Fork; body() runs in the child and returns a dict for the parent."""
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r)
        signal.alarm(60)
        try:
            result = {"ok": True, **body()}
        except BaseException as error:
            result = {"ok": False, "error": f"{type(error).__name__}: {error}"}
        os.write(w, json.dumps(result).encode())
        os._exit(0)
    os.close(w)
    data = b""
    while chunk := os.read(r, 1 << 16):
        data += chunk
    os.close(r)
    _, status = os.waitpid(pid, 0)
    report = json.loads(data) if data else {"ok": False, "error": "no report"}
    report["exit"] = os.waitstatus_to_exitcode(status)
    return report


def same_order(values, execution=None):
    order = ma.sort_indices(pa.array(values), execution=execution)
    return bool(np.array_equal(order, np.argsort(values, kind="stable")))


# Large enough that the native CPU sort splits the work across lanes.
VALUES = np.random.default_rng(1).integers(-(1 << 40), 1 << 40, 1 << 21)
'''


def run_scenario(test, body, timeout=180):
    script = PRELUDE + textwrap.dedent(body)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT / "python"), env.get("PYTHONPATH")]))
    try:
        done = subprocess.run([sys.executable, "-B", "-c", script], env=env, capture_output=True,
                              text=True, timeout=timeout)
    except subprocess.TimeoutExpired as error:
        test.fail(f"scenario hung:\n{error.stdout}\n{error.stderr}")
    test.assertEqual(done.returncode, 0, f"scenario failed:\n{done.stdout}\n{done.stderr}")
    lines = done.stdout.strip().splitlines()
    test.assertTrue(lines, f"no report:\n{done.stderr}")
    return json.loads(lines[-1])


class ForkTests(unittest.TestCase):
    def assertChildOk(self, report):
        self.assertTrue(report.get("ok"), report)
        self.assertEqual(report.get("exit"), 0, report)

    def test_fork_after_import(self):
        # The parent imports metal_arrow but never loads the native library,
        # so the child loads it after the fork and must learn of the fork
        # from the kernel. Before the fix, Metal initialized in the child and
        # aborted in the Objective-C runtime.
        report = run_scenario(self, '''
            threading.Thread(target=lambda: None).start()  # a multithreaded parent

            def child():
                ctx = _context.get_context()
                small = pa.array([5, 3, 9, 1])
                out = {"metal": ctx.metal, "take": ma.take(small, pa.array([3, 0])).to_pylist(),
                       "filter": ma.filter(small, pa.array([True, False, True, False])).to_pylist(),
                       "sort": same_order(VALUES), "sort_cpu": same_order(VALUES, "cpu")}
                try:
                    ma.take(small, pa.array([0]), execution="gpu")
                    out["gpu"] = "ran"
                except ma.NativeError as error:
                    out["gpu"] = error.status
                return out

            print(json.dumps(run_child(child)))
        ''')
        self.assertChildOk(report)
        self.assertFalse(report["metal"])
        self.assertEqual(report["take"], [1, 5])
        self.assertEqual(report["filter"], [5, 9])
        self.assertTrue(report["sort"] and report["sort_cpu"])
        self.assertEqual(report["gpu"], ENOTSUP)

    def test_fork_after_first_native_call(self):
        # The parent's first calls initialize Metal (on a Metal build) and
        # start libdispatch workers, whose queues are poisoned in a child.
        # Before the fix, the child's parallel CPU sort crashed in libdispatch.
        report = run_scenario(self, '''
            ctx = _context.get_context()
            parent = {"metal": ctx.metal, "sort": same_order(VALUES), "sort_cpu": same_order(VALUES, "cpu")}

            def check_fresh():
                fresh = _context.get_context()
                return {"new": fresh is not ctx, "metal": fresh.metal,
                        "sort": same_order(VALUES), "sort_cpu": same_order(VALUES, "cpu")}

            def child():
                out = {}
                try:
                    with ctx.borrow():
                        out["inherited"] = "usable"
                except ma.NativeError as error:
                    out["inherited"] = [error.status, str(error)]
                ctx.close()  # releases nothing in the child
                out.update(check_fresh())
                out["grandchild"] = run_child(check_fresh)
                return out

            report = run_child(child)
            report["parent"] = parent
            report["parent_after"] = {"same": _context.get_context() is ctx, "metal": ctx.metal,
                                      "sort": same_order(VALUES), "sort_cpu": same_order(VALUES, "cpu")}
            print(json.dumps(report))
        ''')
        self.assertChildOk(report)
        self.assertEqual(report["inherited"][0], ESTATE)
        self.assertIn("after fork", report["inherited"][1])
        for scope in (report, report["grandchild"]):
            self.assertTrue(scope["new"], scope)
            self.assertFalse(scope["metal"], scope)
            self.assertTrue(scope["sort"] and scope["sort_cpu"], scope)
        self.assertChildOk(report["grandchild"])
        parent, after = report["parent"], report["parent_after"]
        self.assertTrue(parent["sort"] and parent["sort_cpu"])
        self.assertTrue(after["same"] and after["sort"] and after["sort_cpu"])
        self.assertEqual(after["metal"], parent["metal"])

    def test_fork_while_other_threads_hold_locks(self):
        # Deterministic form of a fork during first context creation: other
        # threads hold the context and extension locks, and an existing
        # context's lock, when the parent forks.
        report = run_scenario(self, '''
            old = _context.Context()
            locks = [_context._lock, _native._lock, old.lock]
            holding = threading.Barrier(len(locks) + 1)
            release = threading.Event()

            def hold(lock):
                with lock:
                    holding.wait()
                    release.wait()

            threads = [threading.Thread(target=hold, args=(lock,)) for lock in locks]
            for thread in threads:
                thread.start()
            holding.wait()

            def child():
                out = {"context_lock": _context._lock.locked(), "native_lock": _native._lock.locked()}
                try:
                    with old.borrow():
                        out["inherited"] = "usable"
                except ma.NativeError as error:
                    out["inherited"] = error.status
                old.close()
                out["metal"] = _context.get_context().metal
                out["take"] = ma.take(pa.array([5, 3, 9]), pa.array([2, 0])).to_pylist()
                out["sort"] = same_order(VALUES)
                return out

            report = run_child(child)
            release.set()
            for thread in threads:
                thread.join()
            old.close()
            print(json.dumps(report))
        ''')
        self.assertChildOk(report)
        self.assertFalse(report["context_lock"] or report["native_lock"])
        self.assertEqual(report["inherited"], ESTATE)
        self.assertFalse(report["metal"])
        self.assertEqual(report["take"], [9, 5])
        self.assertTrue(report["sort"])

    def test_fork_during_first_context_creation(self):
        # The race itself: another thread creates the first context (loading
        # the library and probing Metal) while the parent forks. The delays
        # span the creation window of both the Metal and CPU-only libraries.
        for delay in (0, 0.0002, 0.0005, 0.001, 0.002, 0.004, 0.008, 0.016):
            with self.subTest(delay=delay):
                report = run_scenario(self, f'''
                    worker = threading.Thread(target=_context.get_context)
                    worker.start()
                    threading.Event().wait({delay})

                    def child():
                        ctx = _context.get_context()
                        return {{"metal": ctx.metal,
                                 "take": ma.take(pa.array([5, 3, 9]), pa.array([2, 0])).to_pylist()}}

                    report = run_child(child)
                    worker.join()
                    print(json.dumps(report))
                ''', timeout=120)
                self.assertChildOk(report)
                self.assertFalse(report["metal"])
                self.assertEqual(report["take"], [9, 5])

    def test_fork_pools(self):
        # Both multiprocessing fork pools, from a parent that never loaded the
        # native library. A dead worker made Pool.map hang before the fix.
        report = run_scenario(self, '''
            import multiprocessing
            from concurrent.futures import ProcessPoolExecutor

            def sorts(seed):
                values = np.random.default_rng(seed).normal(size=300_000)
                return same_order(values)

            def take_ends(n):
                values = pa.array(np.arange(n, dtype=np.int64))
                return ma.take(values, pa.array(np.array([0, n - 1], dtype=np.int64))).to_pylist()

            if __name__ == "__main__":
                fork = multiprocessing.get_context("fork")
                with fork.Pool(2) as pool:
                    sorted_ok = pool.map_async(sorts, range(4)).get(timeout=120)
                with ProcessPoolExecutor(2, mp_context=fork) as pool:
                    taken = list(pool.map(take_ends, [10, 20, 30], timeout=120))
                print(json.dumps({"sorted": sorted_ok, "taken": taken}))
        ''', timeout=300)
        self.assertEqual(report["sorted"], [True] * 4)
        self.assertEqual(report["taken"], [[0, 9], [0, 19], [0, 29]])

    def test_prepared_count_close_in_child(self):
        try:
            import polars  # noqa: F401
        except ImportError:
            self.skipTest("polars is not installed")
        report = run_scenario(self, '''
            import polars as pl
            from metal_arrow import polars as mpl

            prepared = mpl.prepare_count_where(pl.DataFrame({"k": [1, 2, 3, 4]}), "k")
            held, release = threading.Event(), threading.Event()

            def hold():
                with prepared._lock:
                    held.set()
                    release.wait()

            thread = threading.Thread(target=hold)
            thread.start()
            held.wait()

            def child():
                out = {}
                try:
                    prepared.count_where(">", 2)
                    out["count"] = "ran"
                except RuntimeError as error:
                    out["count"] = str(error)
                prepared.close()  # the lock is held by a thread that is not in the child
                out["closed"] = True
                return out

            report = run_child(child)
            release.set()
            thread.join()
            report["parent_count"] = prepared.count_where(">", 2)
            prepared.close()
            print(json.dumps(report))
        ''')
        self.assertChildOk(report)
        self.assertIn("another process", report["count"])
        self.assertTrue(report["closed"])
        self.assertEqual(report["parent_count"], 2)


if __name__ == "__main__":
    unittest.main()
