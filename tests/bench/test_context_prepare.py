"""Ownership, ordering and ABI checks for the explicit startup experiment."""
import ctypes as c
import os
import select
import signal
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import warnings

from bench.polars_relational import context_prepare as prepare


class Function:
    def __init__(self, call):
        self.call = call

    def __call__(self, *arguments):
        return self.call(*arguments)


class Core:
    def __init__(self):
        self.contexts, self.buffers, self.releases = set(), set(), []
        self.create_interrupt = self.allocate_interrupt = self.release_interrupt = False
        self.allocate_status = 0
        self.allocate_hook = None
        self.caller_ids = []
        for name, call in (("ma_context_create", self.create), ("ma_buffer_zeros", self.allocate),
                           ("ma_buffer_release", self.release_buffer), ("ma_context_release", self.release_context)):
            setattr(self, name, Function(call))

    def create(self, options, out):
        self.contexts.add(31)
        c.cast(out, c.POINTER(c.c_void_p))[0] = 31
        if self.create_interrupt:
            raise KeyboardInterrupt("after context ownership publication")
        return 0

    def allocate(self, context, size, out):
        self.caller_ids.append(threading.get_native_id())
        assert context.value in self.contexts and size == 8
        if self.allocate_status:
            return self.allocate_status
        self.buffers.add(47)
        c.cast(out, c.POINTER(c.c_void_p))[0] = 47
        if self.allocate_hook:
            self.allocate_hook()
        if self.allocate_interrupt:
            raise KeyboardInterrupt("after buffer ownership publication")
        return 0

    def release_buffer(self, value):
        self.buffers.remove(value.value)
        self.releases.append("buffer")
        if self.release_interrupt:
            raise KeyboardInterrupt("after completed buffer release")

    def release_context(self, value):
        assert not self.buffers
        self.contexts.remove(value.value)
        self.releases.append("context")


class ContextPrepareTests(unittest.TestCase):
    def setUp(self):
        self.core = Core()
        self.adapter = object()
        self.import_count = self.normal_count = 0
        self.import_hook = None
        self.context = SimpleNamespace(lib=SimpleNamespace(_name="core"), metal=True)
        self.before_mask = signal.pthread_sigmask(signal.SIG_BLOCK, set())

        def import_module(name):
            if name == "metal_arrow.polars":
                self.import_count += 1
                if self.import_hook:
                    self.import_hook()
                return self.adapter
            if name == "metal_arrow._context":
                return SimpleNamespace(get_context=self.normal_context)
            if name == "metal_arrow._ffi":
                return SimpleNamespace()
            raise AssertionError(name)

        self.enterContext(patch.object(prepare.c, "CDLL", return_value=self.core))
        self.enterContext(patch.object(prepare.importlib, "import_module", side_effect=import_module))

    def normal_context(self):
        self.assertFalse(self.core.contexts or self.core.buffers)
        self.normal_count += 1
        return self.context

    def tearDown(self):
        self.assertFalse(self.core.contexts or self.core.buffers)
        self.assertIsNone(prepare._active_state)
        self.assertEqual(signal.pthread_sigmask(signal.SIG_BLOCK, set()), self.before_mask)

    def test_both_strategies_preserve_caller_probe_and_ownership(self):
        for strategy in ("parallel", "sequential"):
            adapter, context, receipt = prepare.initialize_polars("core", strategy)
            self.assertIs(adapter, self.adapter)
            self.assertIs(context, self.context)
            self.assertTrue(receipt["joined"] and receipt["raw_success"])
            self.assertTrue(receipt["caller_mask_restored"] and receipt["worker_mask_restored"])
            self.assertEqual(receipt["caller_native_id"], threading.get_native_id())
            self.assertNotEqual(receipt["caller_native_id"], receipt["worker_native_id"])
            calls = {call["name"]: call for call in receipt["calls"]}
            self.assertLessEqual(calls["probe_create"]["end_ns"], calls["import_go"]["start_ns"])
            self.assertLessEqual(calls["join"]["end_ns"], calls["probe_buffer_release"]["start_ns"])
            self.assertLessEqual(calls["probe_context_release"]["end_ns"], calls["ordinary_context"]["start_ns"])
            if strategy == "sequential":
                self.assertLessEqual(calls["adapter_import"]["end_ns"], calls["probe_allocate"]["start_ns"])
        self.assertEqual(self.core.caller_ids, [threading.get_native_id()] * 2)

    def test_parallel_import_can_run_during_caller_probe(self):
        importer, probing = threading.Event(), threading.Event()
        def import_hook():
            importer.set()
            self.assertTrue(probing.wait(5))
        def allocate_hook():
            probing.set()
            self.assertTrue(importer.wait(5))
        self.import_hook, self.core.allocate_hook = import_hook, allocate_hook
        prepare.initialize_polars("core")

    def test_output_publication_interruptions_release_all_owners(self):
        for field in ("create_interrupt", "allocate_interrupt"):
            setattr(self.core, field, True)
            receipt = {}
            with self.assertRaises(KeyboardInterrupt):
                prepare.initialize_polars("core", receipt=receipt)
            self.assertTrue(receipt["joined"] and receipt["probe_context_released"])
            self.assertEqual(self.normal_count, 0)
            setattr(self.core, field, False)

    def test_completed_release_interruption_does_not_double_release(self):
        self.core.release_interrupt = True
        with self.assertRaises(KeyboardInterrupt):
            prepare.initialize_polars("core")
        self.assertEqual(self.core.releases, ["buffer", "context"])
        self.assertEqual(self.normal_count, 0)

    def test_release_receipt_failure_still_releases_context(self):
        original = prepare._record
        def record(receipt, name, begin):
            if name == "probe_buffer_release":
                raise RuntimeError("receipt failure")
            original(receipt, name, begin)
        with patch.object(prepare, "_record", side_effect=record), self.assertRaises(RuntimeError):
            prepare.initialize_polars("core")
        self.assertEqual(self.core.releases, ["buffer", "context"])

    def test_gate_receipt_failure_still_joins_and_cleans_up(self):
        original = prepare._record
        def record(receipt, name, begin):
            if name == "import_go":
                raise RuntimeError("gate receipt failure")
            original(receipt, name, begin)
        with patch.object(prepare, "_record", side_effect=record):
            _, _, receipt = prepare.initialize_polars("core")
        self.assertTrue(receipt["joined"])
        self.assertIn("gate receipt failure", receipt["raw_error"])

    def test_raw_failure_keeps_ordinary_fallback_authoritative(self):
        self.core.allocate_status = 2
        self.context.metal = False
        _, context, receipt = prepare.initialize_polars("core")
        self.assertFalse(receipt["raw_success"])
        self.assertFalse(context.metal)
        self.assertEqual(self.normal_count, 1)

    def test_import_error_waits_for_cleanup_before_propagating(self):
        self.import_hook = lambda: (_ for _ in ()).throw(ValueError("adapter import failed"))
        receipt = {}
        with self.assertRaisesRegex(ValueError, "adapter import"):
            prepare.initialize_polars("core", receipt=receipt)
        self.assertTrue(receipt["joined"])
        self.assertEqual(self.core.releases, ["buffer", "context"])

    def test_start_return_interruption_cancels_and_joins_importer(self):
        start = threading.Thread.start
        def interrupted(worker):
            start(worker)
            raise KeyboardInterrupt("after worker ownership publication")
        receipt = {}
        with patch.object(threading.Thread, "start", interrupted), self.assertRaises(KeyboardInterrupt):
            prepare.initialize_polars("core", receipt=receipt)
        self.assertTrue(receipt["joined"])
        self.assertEqual(self.import_count, 0)
        self.assertEqual(self.normal_count, 0)

    def test_prestart_failure_restores_mask_without_claiming_join(self):
        receipt = {}
        with patch.object(threading.Thread, "start", side_effect=RuntimeError("no thread")), self.assertRaises(RuntimeError):
            prepare.initialize_polars("core", receipt=receipt)
        self.assertFalse(receipt["joined"])
        self.assertTrue(receipt["worker_start_ambiguous"])

    def test_fork_child_rejects_before_touching_inherited_entry_lock(self):
        read_fd, write_fd = os.pipe()
        with prepare._entry_lock:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                child = os.fork()
            if child == 0:
                os.close(read_fd)
                try:
                    prepare.initialize_polars("core")
                except prepare.InitializationError:
                    os.write(write_fd, b"guarded")
                os._exit(0)
            os.close(write_fd)
            ready, _, _ = select.select([read_fd], [], [], 5)
            if not ready:
                os.kill(child, 9)
            _, status = os.waitpid(child, 0)
            try:
                self.assertTrue(ready)
                self.assertEqual(status, 0)
                self.assertEqual(os.read(read_fd, 32), b"guarded")
            finally:
                os.close(read_fd)


class RawAbiTests(unittest.TestCase):
    def test_minimal_options_match_the_ordinary_abi(self):
        from metal_arrow import _ffi
        self.assertEqual(c.sizeof(prepare._Options), c.sizeof(_ffi.Options))
        self.assertEqual(prepare._Options._fields_, _ffi.Options._fields_)
        for name, _ in prepare._Options._fields_:
            self.assertEqual(getattr(prepare._Options, name).offset, getattr(_ffi.Options, name).offset)
        self.assertEqual((_ffi.RUNTIME_ABI_VERSION, _ffi.METAL_STORAGE), (1, 2))


if __name__ == "__main__":
    unittest.main()
