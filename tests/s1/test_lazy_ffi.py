"""Every way to obtain a native function binds its ABI before the first call."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as c
import os
from pathlib import Path
import sys
import threading
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from metal_arrow import _ffi as f  # noqa: E402


class LazyFFITests(unittest.TestCase):
    def test_library_overrides_skip_fallback_filesystem_work(self):
        from metal_arrow import _startup as runtime
        for environment, expected in (
                ({"MA_LIBRARY": "relative/new.dylib", "MA_S1_LIBRARY": "old.dylib"}, "relative/new.dylib"),
                ({"MA_LIBRARY": "", "MA_S1_LIBRARY": "relative/old.dylib"}, "relative/old.dylib")):
            with self.subTest(environment=environment), patch.dict(os.environ, environment, clear=True), \
                    patch.object(Path, "resolve", side_effect=AssertionError("fallback resolved")), \
                    patch.object(Path, "exists", side_effect=AssertionError("fallback inspected")):
                self.assertEqual(runtime.library_path(), Path(expected))

    def test_fallback_search_resolves_once_and_prefers_package(self):
        from metal_arrow import _startup as runtime
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "python" / "metal_arrow" / "_startup.py"
            package = source.parent / "lib" / "libmetalarrow.dylib"
            checkout = root / ".build" / "s1" / "libmetalarrow.dylib"
            for library in (package, checkout):
                library.parent.mkdir(parents=True)
                library.write_bytes(b"test library path")
            expected_package, expected_checkout = package.resolve(), checkout.resolve()
            calls, resolve = [], Path.resolve
            def counted(path, *args, **keywords):
                calls.append(path)
                return resolve(path, *args, **keywords)
            with patch.dict(os.environ, {}, clear=True), patch.object(runtime, "__file__", str(source)), \
                    patch.object(Path, "resolve", counted):
                self.assertEqual(runtime.library_path(), expected_package)
                self.assertEqual(calls, [source])
                calls.clear()
                package.unlink()
                self.assertEqual(runtime.library_path(), expected_checkout)
                self.assertEqual(calls, [source])
                calls.clear()
                checkout.unlink()
                with self.assertRaisesRegex(OSError, "libmetalarrow.dylib not found"):
                    runtime.library_path()
                self.assertEqual(calls, [source])

    def test_indexed_and_attribute_access_are_typed_before_call(self):
        lib = f.load()
        self.assertNotIn("ma_checked_add", vars(lib))
        indexed = lib["ma_checked_add"]
        attribute = lib.ma_checked_add
        for function in (indexed, attribute):
            self.assertEqual(function.argtypes, [c.c_uint64, c.c_uint64, c.POINTER(c.c_uint64)])
            self.assertIs(function.restype, c.c_int)
            result = c.c_uint64()
            self.assertEqual(function(1 << 48, 7, c.byref(result)), f.OK)
            self.assertEqual(result.value, (1 << 48) + 7)
        self.assertIs(lib.ma_checked_add, attribute)
        self.assertIsNot(lib["ma_checked_add"], indexed)  # ctypes indexed lookup is uncached
        self.assertIsNone(lib["ma_context_release"].restype)
        self.assertIs(lib["ma_status_message"].restype, c.c_char_p)
        self.assertIsInstance(lib["ma_status_message"](f.OK), bytes)

    def test_concurrent_first_access_never_exposes_an_untyped_function(self):
        lib = f.load()
        barrier = threading.Barrier(8)

        def add(index):
            barrier.wait(timeout=10)
            function = lib.ma_checked_add
            self.assertEqual(function.argtypes, [c.c_uint64, c.c_uint64, c.POINTER(c.c_uint64)])
            self.assertIs(function.restype, c.c_int)
            result = c.c_uint64()
            self.assertEqual(function(1 << 48, index, c.byref(result)), f.OK)
            return result.value

        with ThreadPoolExecutor(max_workers=8) as workers:
            self.assertEqual(list(workers.map(add, range(8))), [(1 << 48) + i for i in range(8)])

    def test_prepared_wrapper_reuse_preserves_owner_and_lazy_binding(self):
        owner = c.CDLL(str(f.library_path()))
        prepared = f.load(_library=owner)
        self.assertIs(prepared._ma_owner, owner)
        self.assertEqual(prepared._handle, owner._handle)
        self.assertNotIn("ma_checked_add", vars(prepared))
        with patch.object(f, "_signatures", side_effect=AssertionError("metadata rebuilt")), \
                patch.object(c, "_dlopen", side_effect=AssertionError("library reloaded")):
            reused = f.load(_library=prepared)
        self.assertIs(reused, prepared)
        self.assertNotIn("ma_checked_add", vars(reused))
        result = c.c_uint64()
        self.assertEqual(reused.ma_checked_add(11, 7, c.byref(result)), f.OK)
        self.assertEqual(result.value, 18)
        # Explicit path and ordinary loads retain their existing fresh-wrapper
        # behavior; only the private already-prepared route is reused.
        self.assertIsNot(f.load(prepared._name, _library=prepared), prepared)
        self.assertIsNot(f.load(), prepared)
        # Existing profilers wrap the factory with a function. Recognition of
        # an already typed owner must use the underlying type, not the hook.
        with patch.object(f, "_Library", wraps=f._Library):
            self.assertIs(f.load(_library=prepared), prepared)
            self.assertIsNot(f.load(), prepared)
            wrapped_owner = f.load(_library=owner)
            self.assertIs(wrapped_owner._ma_owner, owner)
            self.assertIsNot(wrapped_owner, prepared)

    def test_missing_optional_signature_keeps_hasattr_fallback(self):
        # Model a newer adapter paired with an older core that lacks an optional
        # export: merely knowing its signature must not force symbol lookup.
        missing = "ma_optional_export_absent_from_this_library"
        signatures = {**f._signatures(), missing: ([c.c_void_p], c.c_int)}
        with patch.object(f, "_signatures", return_value=signatures):
            lib = f.load()
        self.assertFalse(hasattr(lib, missing))
        with self.assertRaises(AttributeError):
            lib[missing]
        result = c.c_uint64()
        self.assertEqual(lib.ma_checked_add(1 << 48, 9, c.byref(result)), f.OK)
        self.assertEqual(result.value, (1 << 48) + 9)


if __name__ == "__main__":
    unittest.main()
