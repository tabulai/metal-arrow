"""Public opt-in startup, import compatibility, and real-signal ownership."""
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import unittest

ROOT = Path(__file__).resolve().parents[2]


class PolarsStartupTests(unittest.TestCase):
    def script(self, source, *, common=True):
        prelude = "import ctypes, os, signal, sys\n"
        if common:
            prelude += "import numpy, pyarrow, polars\n"
        result = subprocess.run([sys.executable, "-B", "-c", prelude + textwrap.dedent(source)],
                                env={**os.environ, "PYTHONPATH": str(ROOT / "python")},
                                text=True, capture_output=True, timeout=40)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_root_is_light_and_existing_exports_keep_identity(self):
        self.script('''
            def unexpected(*args):
                raise AssertionError("package import loaded a library")
            ctypes._dlopen = unexpected
            import metal_arrow as ma
            assert not {"numpy", "pyarrow", "polars", "metal_arrow._ffi"} & sys.modules.keys()
            assert "prepare_polars" in ma.__all__ and "prepare_polars" in dir(ma)
            prepare = ma.prepare_polars
            assert "metal_arrow._context" not in sys.modules
            assert not {"numpy", "pyarrow", "polars"} & sys.modules.keys()
        ''', common=False)
        self.script('''
            import inspect, pickle
            import metal_arrow as ma
            from metal_arrow._context import get_context, NativeError
            from metal_arrow.relational import filter_where, group_sum, left_join_unique
            assert ma.get_context is get_context and ma.NativeError is NativeError
            assert ma.filter_where is filter_where and ma.group_sum is group_sum
            assert ma.left_join_unique is left_join_unique
            assert str(inspect.signature(ma.take)) == "(values, indices, execution=None)"
            assert str(inspect.signature(ma.prepare_polars)) == "()"
            assert pickle.loads(pickle.dumps(ma.take)) is ma.take
            assert pickle.loads(pickle.dumps(ma.filter_where)) is ma.filter_where
            namespace = {}
            exec("from metal_arrow import *", namespace)
            assert set(ma.__all__) <= namespace.keys()
            assert namespace["prepare_polars"] is ma.prepare_polars
            assert ma.np is numpy and ma.pa is pyarrow
        ''')

    def test_repeated_concurrent_calls_reuse_context_and_match_polars(self):
        self.script('''
            from concurrent.futures import ThreadPoolExecutor
            from metal_arrow import prepare_polars
            from metal_arrow import _startup as s
            begin, starts = s._begin_probe, []
            def counted(*args):
                starts.append(1)
                return begin(*args)
            s._begin_probe = counted
            with ThreadPoolExecutor(max_workers=6) as pool:
                results = list(pool.map(lambda _: prepare_polars(), range(12)))
            adapter, context = results[0]
            assert all(a is adapter and c is context for a, c in results)
            assert len(starts) <= 1
            assert all(value == 0 for value in context.counters().values())
            frame = polars.DataFrame({"x": [1, 2, 3]})
            actual = adapter.take(frame, [2, 0])
            assert actual.equals(frame[[2, 0]])
            assert not s._pending_releases
        ''')

    def test_canonical_helpers_and_runtime_shim_keep_identity_without_loading(self):
        self.script('''
            import pickle, threading
            from unittest.mock import patch
            def unexpected(*args, **keywords):
                raise AssertionError("ordinary import started native work")
            with patch.object(ctypes, "_dlopen", unexpected), patch.object(threading.Thread, "start", unexpected):
                import metal_arrow as ma
                from metal_arrow import _startup as s, _ffi as f
                from metal_arrow import _context as contexts
                assert "metal_arrow._runtime" not in sys.modules
                from metal_arrow import _runtime as compatibility
                assert compatibility.Options is s.Options is f.Options
                assert compatibility.library_path is s.library_path is f.library_path
                assert compatibility.default_memory_limit is s.default_memory_limit
                assert contexts._default_memory_limit is s.default_memory_limit
                assert f.Options.__module__ == "metal_arrow._ffi"
                assert pickle.loads(pickle.dumps(f.Options)) is f.Options
                assert ma.prepare_polars is s.prepare_polars
                assert ma.prepare_polars.__module__ == "metal_arrow._startup"
                assert pickle.loads(pickle.dumps(ma.prepare_polars)) is ma.prepare_polars
                assert contexts._context is None and not s._pending_releases
        ''')

    def test_failed_required_prebinding_releases_probe_before_retry(self):
        self.script('''
            from metal_arrow import prepare_polars
            from metal_arrow import _startup as s, _ffi as f
            inherited = f._Library.__getattr__
            def missing(self, name):
                if name == "ma_context_create":
                    raise AttributeError("ma_context_create intentionally unavailable")
                return inherited(self, name)
            f._Library.__getattr__ = missing
            try:
                try:
                    prepare_polars()
                    raise AssertionError("missing required export was ignored")
                except AttributeError as error:
                    assert "ma_context_create" in str(error)
                assert not s._pending_releases
                from metal_arrow import _context as contexts
                assert contexts._context is None
            finally:
                f._Library.__getattr__ = inherited
            assert prepare_polars()[1].handle
        ''')

    def test_optional_prebinding_uses_legacy_release_fallback(self):
        self.script('''
            from metal_arrow import prepare_polars
            from metal_arrow import _ffi as f
            inherited = f._Library.__getattr__
            def legacy(self, name):
                if name in ("ma_context_release_slot", "ma_buffer_release_slot"):
                    raise AttributeError(name)
                return inherited(self, name)
            f._Library.__getattr__ = legacy
            try:
                adapter, context = prepare_polars()
                assert context.handle
                assert context._slot_release is None and context._buffer_slot_release is None
                context.close()
            finally:
                f._Library.__getattr__ = inherited
        ''')

    def test_binding_precedes_wait_without_publishing_shared_context(self):
        self.script('''
            from metal_arrow import prepare_polars
            from metal_arrow import _startup as s
            events, prepared = [], []
            binding, waiting, publishing = s._prepare_library, s._wait_probe, s._shared_context
            beginning = s._begin_probe
            def begin(*args):
                assert "metal_arrow._runtime" not in sys.modules
                return beginning(*args)
            s._begin_probe = begin
            def bind(library):
                from metal_arrow import _context as contexts
                assert contexts._context is None
                assert s._pending_releases
                typed = binding(library)
                assert typed._ma_owner is library and typed._handle == library._handle
                from metal_arrow import _ffi as f
                assert "ma_context_create" in vars(typed)
                assert typed.ma_context_create.argtypes == [ctypes.POINTER(f.Options), ctypes.POINTER(ctypes.c_void_p)]
                assert typed.ma_context_create.restype is ctypes.c_int
                for name in ("ma_context_release_slot", "ma_buffer_release_slot"):
                    function = getattr(typed, name, None)
                    if function is not None:
                        assert name in vars(typed)
                        assert function.argtypes == [ctypes.POINTER(ctypes.c_void_p)]
                        assert function.restype is ctypes.c_int
                assert contexts._context is None
                events.append("binding")
                prepared.append(typed)
                return typed
            def wait(*args):
                from metal_arrow import _context as contexts
                assert events == ["binding"] and contexts._context is None
                events.append("wait")
                return waiting(*args)
            def publish(library, ready):
                assert library is prepared[0] and not s._pending_releases
                assert events in (["binding"], ["binding", "wait"])
                context = publishing(library, ready)
                assert context.lib is library
                events.append("published")
                return context
            s._prepare_library, s._wait_probe, s._shared_context = bind, wait, publish
            assert prepare_polars()[1].handle
            assert events[-1] == "published"
        ''')

    def test_binding_error_and_real_sigint_release_probe_before_retry(self):
        for failure in ("error", "signal"):
            with self.subTest(failure=failure):
                self.script('''
                    from metal_arrow import prepare_polars
                    from metal_arrow import _startup as s
                    original = s._prepare_library
                    def interrupted(library):
                        result = original(library)
                        from metal_arrow import _context as contexts
                        assert contexts._context is None
                        assert s._pending_releases
                        if FAILURE == "signal":
                            os.kill(os.getpid(), signal.SIGINT)
                        raise MemoryError("injected typed metadata failure")
                    s._prepare_library = interrupted
                    try:
                        prepare_polars()
                        raise AssertionError("binding failure did not propagate")
                    except (KeyboardInterrupt, MemoryError) as error:
                        assert isinstance(error, KeyboardInterrupt if FAILURE == "signal" else MemoryError)
                    assert not s._pending_releases
                    from metal_arrow import _context as contexts
                    assert contexts._context is None
                    s._prepare_library = original
                    assert prepare_polars()[1].handle
                '''.replace('FAILURE', repr(failure)))

    def test_existing_context_survives_adapter_failure_and_reentry_rejects(self):
        self.script('''
            from metal_arrow import get_context, prepare_polars
            from metal_arrow import _startup as s
            context = get_context()
            handle = context.handle
            original = s._import_adapter
            def failure():
                raise ImportError("expected adapter failure")
            s._import_adapter = failure
            try:
                prepare_polars()
                raise AssertionError("missing import failure")
            except ImportError:
                pass
            assert context.handle == handle
            def recursive():
                prepare_polars()
            s._import_adapter = recursive
            try:
                prepare_polars()
                raise AssertionError("missing recursion guard")
            except RuntimeError as e:
                assert "recursively" in str(e)
            assert context.handle == handle
            s._import_adapter = original
            assert prepare_polars()[1] is context
        ''')

    def test_bad_memory_limits_and_library_errors_leave_no_owner(self):
        self.script('''
            from metal_arrow import prepare_polars
            from metal_arrow import _startup as s
            for value in ("-1", "0", str(1 << 64), "not-a-number"):
                os.environ["MA_MEMORY_LIMIT"] = value
                try:
                    prepare_polars()
                    raise AssertionError(value)
                except ValueError:
                    pass
                assert not s._pending_releases
            os.environ.pop("MA_MEMORY_LIMIT")
            os.environ["MA_LIBRARY"] = "/missing/metal-arrow-startup-library.dylib"
            try:
                prepare_polars()
                raise AssertionError("missing load failure")
            except OSError:
                pass
            assert not s._pending_releases
        ''')

    def test_library_selection_is_pinned_during_adapter_import(self):
        self.script('''
            from metal_arrow import prepare_polars
            from metal_arrow import _startup as s
            selected = os.path.realpath(str(s.library_path()))
            original = s._import_adapter
            def changed():
                os.environ["MA_LIBRARY"] = "/missing/changed-during-import.dylib"
                return original()
            s._import_adapter = changed
            adapter, context = prepare_polars()
            assert os.path.realpath(context.lib._name) == selected
            assert not s._pending_releases
        ''')

    def test_relative_library_owner_survives_cwd_change_without_reloading(self):
        self.script('''
            import tempfile
            from metal_arrow import prepare_polars
            from metal_arrow import _startup as s
            selected = s.library_path().resolve()
            os.chdir(selected.parent.parent)
            os.environ["MA_LIBRARY"] = str(selected.relative_to(selected.parent.parent))
            loads, owners = [], []
            original_dlopen = ctypes._dlopen
            def dlopen(*args):
                loads.append(args[0])
                return original_dlopen(*args)
            ctypes._dlopen = dlopen
            original_load = s._load_library
            def load():
                result = original_load()
                owners.append(result[0])
                return result
            s._load_library = load
            original_import = s._import_adapter
            with tempfile.TemporaryDirectory() as directory:
                def changed():
                    os.chdir(directory)
                    os.environ["MA_LIBRARY"] = "/missing/changed-native-library.dylib"
                    return original_import()
                s._import_adapter = changed
                adapter, context = prepare_polars()
                assert context.lib._handle == owners[0]._handle
                assert context.lib._ma_owner is owners[0]
                assert len(loads) == 1, loads
                os.chdir(selected.parent)
        ''')

    def test_concurrent_partial_context_import_is_supported(self):
        self.script('''
            import importlib.abc, importlib.machinery, threading
            from metal_arrow import prepare_polars
            from metal_arrow import _startup as s
            entered, release = threading.Event(), threading.Event()
            class Gate(importlib.abc.MetaPathFinder):
                def find_spec(self, fullname, path=None, target=None):
                    if fullname != "metal_arrow._context":
                        return None
                    spec = importlib.machinery.PathFinder.find_spec(fullname, path)
                    delegate = spec.loader
                    class Loader:
                        def create_module(self, spec):
                            return delegate.create_module(spec)
                        def exec_module(self, module):
                            entered.set()
                            assert release.wait(10)
                            delegate.exec_module(module)
                    spec.loader = Loader()
                    return spec
            gate = Gate()
            sys.meta_path.insert(0, gate)
            errors = []
            def importing():
                try:
                    import metal_arrow._context
                except BaseException as error:
                    errors.append(error)
            thread = threading.Thread(target=importing)
            thread.start()
            assert entered.wait(10)
            original = s._has_context
            def checked():
                assert "metal_arrow._context" in sys.modules
                assert not hasattr(sys.modules["metal_arrow._context"], "_context")
                try:
                    return original()
                finally:
                    release.set()
            s._has_context = checked
            try:
                assert prepare_polars()[1].handle
            finally:
                release.set()
                thread.join()
                sys.meta_path.remove(gate)
            assert not errors, errors
        ''')

    def test_missing_optional_dependency_releases_started_probe(self):
        self.script('''
            import importlib.abc
            from metal_arrow import prepare_polars
            from metal_arrow import _startup as s
            class MissingPolars(importlib.abc.MetaPathFinder):
                def find_spec(self, fullname, path=None, target=None):
                    if fullname == "polars":
                        raise ModuleNotFoundError("No module named 'polars'", name="polars")
            guard = MissingPolars()
            sys.meta_path.insert(0, guard)
            try:
                prepare_polars()
                raise AssertionError("missing optional dependency error")
            except ModuleNotFoundError as error:
                assert error.name == "polars"
            assert not s._pending_releases
            sys.meta_path.remove(guard)
            assert prepare_polars()[1].handle
        ''', common=False)

    def test_real_sigint_at_owned_boundaries_and_retry(self):
        for stage in ("begin", "import", "wait", "release"):
            with self.subTest(stage=stage):
                self.script('''
                    import threading
                    from metal_arrow import prepare_polars
                    from metal_arrow import _startup as s
                    stage = STAGE
                    library, available = s._load_library()
                    if not available:
                        # Legacy libraries have no asynchronous owner to test.
                        sys.exit(0)
                    original_load = s._load_library
                    delivered = []
                    def interrupt():
                        if not delivered:
                            delivered.append(1)
                            os.kill(os.getpid(), signal.SIGINT)
                    if stage == "release":
                        release = library.ma_startup_probe_release
                        def release_then_signal(slot):
                            status = release(slot)
                            interrupt()
                            return status
                        library.ma_startup_probe_release = release_then_signal
                        s._load_library = lambda: (library, True)
                    else:
                        name = {"begin": "_begin_probe", "import": "_import_adapter",
                                "wait": "_wait_probe"}[stage]
                        original = getattr(s, name)
                        def after(*args):
                            result = original(*args)
                            interrupt()
                            return result
                        setattr(s, name, after)
                    try:
                        prepare_polars()
                        # A CPU build never reaches wait/release (no token).
                        assert stage in ("wait", "release") and not delivered
                    except KeyboardInterrupt:
                        assert delivered
                    assert not s._pending_releases
                    if stage != "release":
                        setattr(s, name, original)
                    s._load_library = original_load
                    adapter, context = prepare_polars()
                    assert context.handle and not s._pending_releases
                '''.replace('STAGE', repr(stage)))

    def test_real_sigint_scheduled_while_waiting_joins_before_retry(self):
        self.script('''
            import threading
            from metal_arrow import prepare_polars
            from metal_arrow import _startup as s
            original = s._wait_probe
            timers, entered = [], []
            def waiting(*args):
                entered.append(1)
                timer = threading.Timer(0.0001, lambda: os.kill(os.getpid(), signal.SIGINT))
                timers.append(timer)
                timer.start()
                try:
                    return original(*args)
                finally:
                    timer.join()
            s._wait_probe = waiting
            try:
                prepare_polars()
                assert not entered  # CPU or legacy fallback
            except KeyboardInterrupt:
                assert entered
            for timer in timers:
                timer.join()
            assert not s._pending_releases
            s._wait_probe = original
            assert prepare_polars()[1].handle
        ''')

    def test_context_creation_signal_releases_published_output_once(self):
        self.script('''
            from metal_arrow import prepare_polars
            from metal_arrow import _startup as s
            original = s._shared_context
            released, interrupted = [], []
            def creating(library, ready):
                from metal_arrow import _context as contexts, _ffi as f
                original_load = f.load
                def load(path=None, **keywords):
                    lib = original_load(path, **keywords)
                    if not hasattr(lib, "ma_context_release_slot"):
                        return lib
                    create, release = lib.ma_context_create, lib.ma_context_release_slot
                    def checked_create(*args):
                        status = create(*args)
                        if status == 0 and not interrupted:
                            interrupted.append(1)
                            os.kill(os.getpid(), signal.SIGINT)
                        return status
                    def checked_release(*args):
                        released.append(1)
                        return release(*args)
                    lib.ma_context_create = checked_create
                    lib.ma_context_release_slot = checked_release
                    return lib
                f.load = load
                try:
                    return original(library, ready)
                finally:
                    f.load = original_load
            s._shared_context = creating
            try:
                prepare_polars()
                assert not interrupted
            except KeyboardInterrupt:
                assert interrupted and len(released) == 1
            assert not s._pending_releases
            s._shared_context = original
            assert prepare_polars()[1].handle
        ''')

    def test_repeated_real_sigint_cleanup_preserves_signal_policy(self):
        self.script('''
            from metal_arrow import prepare_polars
            from metal_arrow import _startup as s
            library, available = s._load_library()
            if not available:
                sys.exit(0)
            handler = signal.getsignal(signal.SIGINT)
            mask = signal.pthread_sigmask(signal.SIG_BLOCK, set())
            release = library.ma_startup_probe_release
            attempts, releases = [], []
            def interrupted_release(slot):
                attempts.append(1)
                if len(attempts) == 1:
                    os.kill(os.getpid(), signal.SIGINT)
                status = release(slot)
                releases.append(1)
                os.kill(os.getpid(), signal.SIGINT)
                return status
            library.ma_startup_probe_release = interrupted_release
            original_load = s._load_library
            s._load_library = lambda: (library, True)
            try:
                prepare_polars()
                assert not attempts  # CPU has no token.
            except KeyboardInterrupt:
                assert len(attempts) == 2 and len(releases) == 1
            assert not s._pending_releases
            assert signal.getsignal(signal.SIGINT) is handler
            assert signal.pthread_sigmask(signal.SIG_BLOCK, set()) == mask
            s._load_library = original_load
            assert prepare_polars()[1].handle
        ''')

    def test_synchronous_fallback_buffer_and_context_slots_are_released(self):
        for stage in ("allocation", "release"):
            with self.subTest(stage=stage):
                self.script('''
                    from metal_arrow import prepare_polars
                    from metal_arrow import _startup as s, _ffi as f
                    stage = STAGE
                    original_load = f.load
                    released, interrupted = [], []
                    def interrupt():
                        if not interrupted:
                            interrupted.append(1)
                            os.kill(os.getpid(), signal.SIGINT)
                    def load(path=None, **keywords):
                        library = original_load(path, **keywords)
                        if getattr(library, "_startup_test_wrapped", False):
                            return library
                        library._startup_test_wrapped = True
                        if not hasattr(library, "ma_buffer_release_slot"):
                            return library
                        allocate = library.ma_buffer_zeros
                        def after_allocation(*args):
                            status = allocate(*args)
                            if status == 0 and stage == "allocation":
                                interrupt()
                            return status
                        library.ma_buffer_zeros = after_allocation
                        for kind in ("buffer", "context"):
                            name = "ma_" + kind + "_release_slot"
                            original = getattr(library, name)
                            def release(slot, original=original, kind=kind):
                                status = original(slot)
                                released.append(kind)
                                if kind == "buffer" and stage == "release":
                                    interrupt()
                                return status
                            setattr(library, name, release)
                        return library
                    f.load = load
                    s._begin_probe = lambda *args: 2
                    try:
                        prepare_polars()
                        assert not interrupted  # CPU or legacy path.
                    except KeyboardInterrupt:
                        assert released == ["buffer", "context"], released
                    assert not s._pending_releases
                    f.load = original_load
                    assert prepare_polars()[1].handle
                '''.replace('STAGE', repr(stage)))

    @unittest.skipUnless(hasattr(os, "fork"), "fork is unavailable")
    def test_fork_in_active_startup_rejects_without_inherited_lock(self):
        self.script('''
            from metal_arrow import prepare_polars
            from metal_arrow import _startup as s
            original = s._import_adapter
            def fork_during_import():
                child = os.fork()
                if child == 0:
                    try:
                        prepare_polars()
                    except RuntimeError as error:
                        os._exit(0 if "fork" in str(error) else 2)
                    os._exit(3)
                assert os.waitpid(child, 0)[1] == 0
                return original()
            s._import_adapter = fork_during_import
            assert prepare_polars()[1].handle
        ''')

    @unittest.skipUnless(hasattr(os, "fork"), "fork is unavailable")
    def test_inherited_context_close_ignores_parent_lock(self):
        self.script('''
            import threading
            from metal_arrow._context import Context
            from metal_arrow import _ffi as f
            context = Context(storage=f.CPU_STORAGE)
            held, finish = threading.Event(), threading.Event()
            def hold():
                with context.lock:
                    held.set()
                    finish.wait()
            thread = threading.Thread(target=hold)
            thread.start()
            held.wait()
            child = os.fork()
            if child == 0:
                context.close()
                fresh = Context(storage=f.CPU_STORAGE)
                fresh.close()
                os._exit(0)
            assert os.waitpid(child, 0)[1] == 0
            finish.set()
            thread.join()
            context.close()
        ''')


if __name__ == "__main__":
    unittest.main()
