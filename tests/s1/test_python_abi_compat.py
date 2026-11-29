"""Small compatibility checks that can also run against an installed cp311-abi3 wheel."""
import ctypes
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa

import metal_arrow as ma
from metal_arrow import _ffi, _native
from metal_arrow._context import Context


class _LegacyDLPack:
    """Expose a producer with the original, unversioned protocol signature."""

    def __init__(self, producer):
        self.producer = producer

    def __dlpack_device__(self):
        return self.producer.__dlpack_device__()

    def __dlpack__(self):
        return self.producer.__dlpack__()


class PythonAbiCompatibility(unittest.TestCase):
    def test_bind_installed_library_path(self):
        path = _ffi.library_path().resolve()
        packaged = path.parent == Path(ma.__file__).resolve().parent / "lib"
        if not packaged and _native._find_extension_so(path) is None:
            self.skipTest("source build without the optional Python extension")
        extension = _native.load_extension(path)
        self.assertIsNotNone(extension, "the compiled extension must load on this Python version")
        library_id = extension.bind_library(str(path))
        self.assertGreater(library_id, 0)
        self.assertEqual(extension.bind_library(os.fsencode(path)), library_id)
        with self.assertRaises(ValueError):
            extension.bind_library(str(path) + "\0suffix")

    def test_ctypes_arrow_capsule_round_trip(self):
        context = Context(lib=_ffi.load(), storage=_ffi.CPU_STORAGE)
        self.addCleanup(context.close)
        field = pa.field("reading", pa.int64(), metadata={b"unit": b"ms"})
        data = pa.chunked_array([[1], [2, None]], type=field.type)
        source = pa.Table.from_arrays([data], schema=pa.schema([field], metadata={b"source": b"test"}))
        table = ma.from_arrow(source, context=context)
        self.assertEqual(pa.Schema._import_from_c_capsule(table.__arrow_c_schema__()), source.schema)
        result = pa.RecordBatchReader._import_from_c_capsule(table.__arrow_c_stream__()).read_all()
        self.assertTrue(result.equals(source, check_metadata=True))
        column = table.column(0)
        self.assertEqual(pa.Array._import_from_c_capsule(*column.__arrow_c_array__()).to_pylist(), [1, 2, None])

    def test_ctypes_capsule_cleanup_on_consumer_error(self):
        # Supplying the CDLL explicitly selects the ctypes-only bridge.
        context = Context(lib=_ffi.load(), storage=_ffi.CPU_STORAGE)
        self.addCleanup(context.close)
        column = ma.column(pa.array([1, 2, 3]), context=context)
        reports = []
        with patch.object(sys, "unraisablehook", reports.append):
            with self.assertRaises(pa.ArrowInvalid):
                # A record batch requires a struct. Its rejected capsules and
                # the other unconsumed exports must release their native owners.
                unused = (column.__arrow_c_stream__(), column.__arrow_c_device_array__(),
                          column.__dlpack__(), column.__dlpack__(max_version=(1, 0)))
                try:
                    pa.RecordBatch._import_from_c_capsule(*column.__arrow_c_array__())
                finally:
                    del unused, column
        self.assertEqual(reports, [])
        memory = _ffi.MemoryInfo(ctypes.sizeof(_ffi.MemoryInfo), _ffi.RUNTIME_ABI_VERSION)
        context.check(context.lib.ma_context_memory_info(context.handle, ctypes.byref(memory)))
        self.assertEqual(memory.owned_bytes, 0)

    def test_numpy_rejects_ctypes_metal_dlpack_and_releases_buffer(self):
        context = Context(lib=_ffi.load())
        self.addCleanup(context.close)
        if not context.metal:
            self.skipTest("requires Metal storage")
        column = ma.column(pa.array([1, 2, 3]), context=context)
        def rejection(producer):
            # NumPy 2.x reports the unsupported device as RuntimeError or BufferError.
            with self.assertRaisesRegex((RuntimeError, BufferError), "(?i)unsupported device") as caught:
                np.from_dlpack(producer)
            return type(caught.exception), caught.exception.args

        reports = []
        with patch.object(sys, "unraisablehook", reports.append):
            error = rejection(column.metal_dlpack())
            self.assertEqual(rejection(_LegacyDLPack(column.metal_dlpack())), error)
        self.assertEqual(reports, [])
        del column
        context.check(context.lib.ma_context_trim(context.handle))
        memory = _ffi.MemoryInfo(ctypes.sizeof(_ffi.MemoryInfo), _ffi.RUNTIME_ABI_VERSION)
        context.check(context.lib.ma_context_memory_info(context.handle, ctypes.byref(memory)))
        self.assertEqual(memory.owned_bytes, 0)
        native = Context()
        self.addCleanup(native.close)
        if native.metal and native.use_native("ma_buffer_export"):
            reference = ma.column(pa.array([1, 2, 3]), context=native)
            self.assertEqual(error, rejection(reference.metal_dlpack()))

    def test_numpy_owns_consumed_ctypes_dlpack_buffer(self):
        context = Context(lib=_ffi.load(), storage=_ffi.CPU_STORAGE)
        self.addCleanup(context.close)
        column = ma.column(pa.array([1, 2, 3]), context=context)
        array = np.from_dlpack(column)
        legacy = np.from_dlpack(_LegacyDLPack(column))
        del column
        np.testing.assert_array_equal(array, [1, 2, 3])
        np.testing.assert_array_equal(legacy, array)
        del array, legacy
        context.check(context.lib.ma_context_trim(context.handle))
        memory = _ffi.MemoryInfo(ctypes.sizeof(_ffi.MemoryInfo), _ffi.RUNTIME_ABI_VERSION)
        context.check(context.lib.ma_context_memory_info(context.handle, ctypes.byref(memory)))
        self.assertEqual(memory.owned_bytes, 0)


if __name__ == "__main__":
    unittest.main()
