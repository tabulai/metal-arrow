"""Ownership and scoped behavior of the opt-in benchmark bootstrap.

The stand-in helper tracks live owned tokens, so error tests can exercise
Python interruption without making failures depend on driver timing. Native
helper tests separately verify joins, retained objects, and its fork guard.
"""

from concurrent.futures import ThreadPoolExecutor
import ctypes as c
import os
import select
import threading
import unittest
from unittest.mock import patch
import warnings

from bench.polars_relational import bootstrap
from metal_arrow import _context, _ffi


class Function:
    def __init__(self, implementation):
        self.implementation = implementation

    def __call__(self, *arguments):
        return self.implementation(*arguments)


class Helper:
    def __init__(self):
        self.lock = threading.Lock()
        self.live = set()
        self.next_token = 1
        self.peak = 0
        self.begin_status = self.wait_status = 0
        self.interrupt_begin = False
        self.barrier = None
        for name in ("begin", "wait", "release", "policy"):
            setattr(self, f"ma_bootstrap_{name}_v1", Function(getattr(self, name)))

    def begin(self, out):
        slot = c.cast(out, c.POINTER(c.c_void_p))
        slot[0] = None
        if self.begin_status:
            return self.begin_status
        with self.lock:
            token = self.next_token
            self.next_token += 1
            self.live.add(token)
            self.peak = max(self.peak, len(self.live))
        slot[0] = token
        if self.interrupt_begin:
            raise KeyboardInterrupt("delivered after native ownership publication")
        if self.barrier is not None:
            self.barrier.wait(timeout=5)
        return 0

    def wait(self, token):
        assert token.value in self.live
        return self.wait_status

    def release(self, token):
        with self.lock:
            self.live.remove(token.value)

    def policy(self, token, requested, relative, actual, actual_relative):
        assert token.value in self.live
        for pointer, kind, value in ((requested, c.c_uint, 33), (relative, c.c_int, 0),
                                     (actual, c.c_uint, 33), (actual_relative, c.c_int, 0)):
            c.cast(pointer, c.POINTER(kind))[0] = value
        return 0


class Core:
    def __init__(self):
        self.released = []

    def ma_context_release(self, handle):
        self.released.append(handle)


class BootstrapLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.helper = Helper()
        self.core = Core()
        self.probe_live_counts = []

        def construct(context, lib=None, storage=None, memory_limit=None):
            self.probe_live_counts.append(len(self.helper.live))
            context.lib = self.core if lib is None else lib
            context.lock = threading.RLock()
            context.pid = os.getpid()
            context.handle = 7
            context.storage = storage or _ffi.METAL_STORAGE
            context.metal = context.storage == _ffi.METAL_STORAGE

        self.construct = construct
        self.enterContext(patch.object(_context.Context, "__init__", construct))
        self.enterContext(patch.object(_ffi, "load", return_value=self.core))
        self.enterContext(patch.object(bootstrap.c, "CDLL", return_value=self.helper))

    def tearDown(self):
        self.assertFalse(self.helper.live, "a failed constructor leaked owned bootstrap work")
        self.assertIsNone(bootstrap._active_scope)

    def test_scope_is_inert_and_explicit_constructors_bypass_it(self):
        with bootstrap.bootstrap_context("unused") as receipt:
            with patch.object(bootstrap, "_load_helper", side_effect=AssertionError("unexpected helper load")):
                cpu = _context.Context(storage=_ffi.CPU_STORAGE)
                supplied = _context.Context(lib=self.core)
                cpu.close()
                supplied.close()
        self.assertEqual(receipt["initializations"], [])
        self.assertIs(_context.Context.__init__, self.construct)

    def test_helper_device_is_owned_through_the_ordinary_probe(self):
        with bootstrap.bootstrap_context("helper") as receipt:
            context = _context.Context()
        self.assertEqual(self.probe_live_counts, [1])
        self.assertIs(_context.Context.__init__, self.construct)
        record, = receipt["initializations"]
        self.assertTrue(record["started"] and record["released"])
        self.assertEqual(record["wait_status"], 0)
        self.assertTrue(all(call["start_ns"] <= call["end_ns"] for call in record["calls"]))
        context.close()

    def test_main_library_failure_releases_and_restores(self):
        with self.assertRaisesRegex(OSError, "main load"), patch.object(_ffi, "load", side_effect=OSError("main load")):
            with bootstrap.bootstrap_context("helper") as receipt:
                _context.Context()
        self.assertTrue(receipt["initializations"][0]["released"])
        self.assertIs(_context.Context.__init__, self.construct)

    def test_interrupt_at_begin_return_cannot_lose_the_token(self):
        self.helper.interrupt_begin = True
        with self.assertRaises(KeyboardInterrupt):
            with bootstrap.bootstrap_context("helper") as receipt:
                _context.Context()
        self.assertTrue(receipt["initializations"][0]["released"])
        self.assertIs(_context.Context.__init__, self.construct)

    def test_begin_failure_does_not_load_the_main_core(self):
        self.helper.begin_status = 1
        with patch.object(_ffi, "load") as load, self.assertRaises(bootstrap.BootstrapError):
            with bootstrap.bootstrap_context("helper"):
                _context.Context()
        load.assert_not_called()

    def test_wait_failure_releases_without_running_the_probe(self):
        self.helper.wait_status = 3
        with self.assertRaises(bootstrap.BootstrapError):
            with bootstrap.bootstrap_context("helper") as receipt:
                _context.Context()
        self.assertEqual(self.probe_live_counts, [])
        self.assertTrue(receipt["initializations"][0]["released"])

    def test_exception_after_context_creation_closes_both_owners(self):
        original_record = bootstrap._record

        def fail_after_probe(record, name, begin):
            if name == "context_probe":
                raise KeyboardInterrupt("after context construction")
            original_record(record, name, begin)

        with patch.object(bootstrap, "_record", side_effect=fail_after_probe), self.assertRaises(KeyboardInterrupt):
            with bootstrap.bootstrap_context("helper"):
                _context.Context()
        self.assertEqual(self.core.released, [7])

    def test_interrupt_at_release_return_closes_the_unpublished_context(self):
        original_release = self.helper.ma_bootstrap_release_v1.implementation

        def release_then_interrupt(token):
            original_release(token)
            raise KeyboardInterrupt("delivered at release return")

        self.helper.ma_bootstrap_release_v1.implementation = release_then_interrupt
        with self.assertRaises(KeyboardInterrupt):
            with bootstrap.bootstrap_context("helper"):
                _context.Context()
        self.assertEqual(self.core.released, [7])
        self.assertIs(_context.Context.__init__, self.construct)

    def test_post_release_receipt_failure_closes_the_unpublished_context(self):
        original_record = bootstrap._record

        def fail_after_release(record, name, begin):
            if name == "helper_release":
                raise RuntimeError("receipt failure after release")
            original_record(record, name, begin)

        with patch.object(bootstrap, "_record", side_effect=fail_after_release), self.assertRaises(RuntimeError):
            with bootstrap.bootstrap_context("helper"):
                _context.Context()
        self.assertEqual(self.core.released, [7])

    def test_partial_scope_activation_restores_constructor_and_active_state(self):
        original = self.construct

        class InterruptInstallation(type):
            def __setattr__(cls, name, value):
                super().__setattr__(name, value)
                if name == "__init__" and value is not original:
                    raise KeyboardInterrupt("after constructor patch")

        class InterruptedContext(_context.Context, metaclass=InterruptInstallation):
            pass

        with patch.object(_context, "Context", InterruptedContext), self.assertRaises(KeyboardInterrupt):
            with bootstrap.bootstrap_context("helper"):
                self.fail("activation should be interrupted")
        self.assertIs(InterruptedContext.__init__, original)
        self.assertIsNone(bootstrap._active_scope)

    def test_receipt_access_failure_after_activation_restores_scope(self):
        class InterruptedReceipt(bootstrap._BootstrapScope):
            def __getattribute__(self, name):
                if name == "receipt" and bootstrap._active_scope is self:
                    raise KeyboardInterrupt("at activated scope return")
                return super().__getattribute__(name)

        with self.assertRaises(KeyboardInterrupt):
            with InterruptedReceipt("helper"):
                self.fail("enter should be interrupted")
        self.assertIs(_context.Context.__init__, self.construct)
        self.assertIsNone(bootstrap._active_scope)

    def test_concurrent_contexts_have_independent_owned_tokens(self):
        self.helper.barrier = threading.Barrier(4)
        with bootstrap.bootstrap_context("helper") as receipt:
            with ThreadPoolExecutor(max_workers=4) as pool:
                contexts = list(pool.map(lambda _: _context.Context(), range(4)))
        self.assertEqual(self.helper.peak, 4)
        self.assertEqual(len(receipt["initializations"]), 4)
        self.assertTrue(all(record["released"] for record in receipt["initializations"]))
        for context in contexts:
            context.close()

    @unittest.skipUnless(hasattr(os, "fork"), "requires fork")
    def test_fork_during_first_context_fails_without_inherited_lock_wait(self):
        entered, resume = threading.Event(), threading.Event()
        errors = []

        def blocked_load():
            entered.set()
            if not resume.wait(timeout=5):
                raise RuntimeError("parent did not resume load")
            return self.core

        def parent_context():
            try:
                _context.get_context().close()
            except BaseException as error:
                errors.append(error)

        with patch.object(_context, "_context", None), patch.object(_context, "_lock", threading.Lock()), \
                patch.object(_ffi, "load", side_effect=blocked_load):
            with bootstrap.bootstrap_context("helper"):
                worker = threading.Thread(target=parent_context)
                worker.start()
                self.assertTrue(entered.wait(timeout=5))
                read_fd, write_fd = os.pipe()
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", DeprecationWarning)
                        child = os.fork()
                    if child == 0:
                        os.close(read_fd)
                        try:
                            try:
                                _context.get_context()
                            except bootstrap.BootstrapError:
                                for arguments in ({"storage": _ffi.METAL_STORAGE}, {"lib": self.core}):
                                    try:
                                        _context.Context(**arguments)
                                    except bootstrap.BootstrapError:
                                        pass
                                    else:
                                        raise AssertionError("explicit constructor escaped the fork guard")
                                explicit = _context.Context(storage=_ffi.CPU_STORAGE)
                                explicit.close()
                                os.write(write_fd, b"guarded")
                            else:
                                os.write(write_fd, b"unexpected success")
                        except BaseException:
                            os.write(write_fd, b"unexpected error")
                        os._exit(0)
                    os.close(write_fd)
                    write_fd = None
                    ready, _, _ = select.select([read_fd], [], [], 5)
                    if not ready:
                        os.kill(child, 9)
                    _, status = os.waitpid(child, 0)
                    self.assertTrue(ready, "child waited on an inherited context lock")
                    self.assertEqual(status, 0)
                    self.assertEqual(os.read(read_fd, 64), b"guarded")
                finally:
                    os.close(read_fd)
                    if write_fd is not None:
                        os.close(write_fd)
                    resume.set()
                    worker.join(timeout=5)
                    self.assertFalse(worker.is_alive())
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
