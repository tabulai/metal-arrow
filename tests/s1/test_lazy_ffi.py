"""Every way to obtain a native function binds its ABI before the first call."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as c
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from metal_arrow import _ffi as f  # noqa: E402


class LazyFFITests(unittest.TestCase):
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
