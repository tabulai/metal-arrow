"""A new pandas call must see writes through foreign Arrow buffer aliases."""
import gc
import os
import weakref
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import metal_arrow as ma
import metal_arrow.pandas as mp
from metal_arrow import _residency
from metal_arrow._context import Context, get_context
from metal_arrow.pandas import _routing


def arrow_series(array):
    return pd.Series(pd.arrays.ArrowExtensionArray(array))


class ResidencyTest(unittest.TestCase):
    def setUp(self):
        try:
            get_context()
        except OSError as exc:
            self.skipTest(str(exc))
        _residency.clear()
        if pd.__version__ == "3.1.1":
            from r4_pilot_test_support import staged_pilot
            self.enterContext(staged_pilot())
        mp.enable(min_rows=0, strict=True)
        if not mp.status()["installed"]:
            self.skipTest("no pandas hooks available on this host/version")
        mp.reset_stats()

    def tearDown(self):
        _residency.clear()
        mp.disable()

    def check_mutation(self, series, mutate, positions):
        first = series.take(positions)
        initial = first.array._pa_array.to_pylist()
        mutate()
        with mp.disabled():
            expected = series.take(positions)
        self.assertNotEqual(initial, expected.array._pa_array.to_pylist())
        actual = series.take(positions)
        self.assertEqual(mp.status()["calls"]["take"]["native"], 2)
        self.assertEqual(mp.status()["residency"]["unregistered_imports"], 2)
        pd.testing.assert_series_equal(actual, expected, check_exact=True)
        self.assertEqual(first.array._pa_array.to_pylist(), initial)

    def test_numpy_values_through_readonly_view(self):
        values = np.array([7, 9, 10], dtype=np.int64)
        view = values.view()
        view.setflags(write=False)
        series = arrow_series(pa.array(view))
        self.check_mutation(series, lambda: values.fill(22), [0])

    def test_numpy_alias_at_shipped_take_threshold(self):
        with patch.dict(os.environ):
            os.environ.pop("MA_PANDAS_MIN_ROWS", None)
            thresholds = _routing.Config().min_rows
        mp.configure(min_rows=thresholds, strict=False)
        values = np.full(thresholds["take"], 7, dtype=np.int64)
        self.check_mutation(arrow_series(pa.array(values)), lambda: values.fill(22), [0])

    def test_sliced_arrow_pool_values(self):
        buf = pa.allocate_buffer(4 * 8)
        values = np.frombuffer(buf, dtype=np.int64)
        values[:] = [4, 7, 9, 10]
        series = arrow_series(pa.Array.from_buffers(pa.int64(), 4, [None, buf]).slice(1))
        self.check_mutation(series, lambda: values.fill(22), [0, 2])

    def test_sliced_validity_bitmap(self):
        # Swap two validity bits in the slice while retaining its declared null count.
        bits = bytearray([0b1011])
        array = pa.Array.from_buffers(pa.int64(), 4, [pa.py_buffer(bits),
                                      pa.py_buffer(np.arange(4, dtype=np.int64))])
        series = arrow_series(array.slice(1, 2))
        self.check_mutation(series, lambda: bits.__setitem__(0, 0b1101), [1, 0])

    def test_dictionary_values(self):
        labels = np.array([7, 9], dtype=np.int64)
        array = pa.DictionaryArray.from_arrays(pa.array([0, 1, 0], type=pa.int8()), pa.array(labels))
        self.check_mutation(arrow_series(array), lambda: labels.fill(22), [0])

    def test_verified_output_and_rewrapped_metadata(self):
        # Exercise both the public pandas route and an Arrow wrapper with different metadata.
        series = arrow_series(pa.array([7, 9, 10]))
        exported = series.take([2, 0, 1])
        before = mp.status()["residency"]["hits"]
        self.assertEqual(exported.take([0]).tolist(), [10])
        self.assertEqual(mp.status()["residency"]["hits"], before + 1)
        values = exported.array._pa_array.chunk(0).buffers()[1]
        bits = bytearray([0b110])
        alias = pa.Array.from_buffers(pa.int64(), 3, [pa.py_buffer(bits), values])
        self.assertEqual(ma.take(alias, [0]).to_pylist(), [None])
        bits[0] = 0b101
        self.assertEqual(ma.take(alias, [0]).to_pylist(), [10])

    def test_export_lifetime(self):
        result = ma.take(pa.array([3, 4]), [1])
        ref = weakref.ref(result)
        self.assertGreater(_residency.resident_bytes(), 0)
        del result
        gc.collect()
        self.assertIsNone(ref())
        self.assertEqual(_residency.resident_bytes(), 0)

    def test_context_isolation_and_eviction(self):
        context = get_context()
        output = arrow_series(pa.array([9, 7])).take([1, 0]).array._pa_array
        other = Context(storage=context.storage)
        try:
            before = mp.status()["residency"]["hits"]
            handle, copied = _residency.acquire(other, output)
            try:
                self.assertGreater(copied, 0)
                self.assertEqual(other.export_chunked(handle).to_pylist(), [7, 9])
            finally:
                other.release("chunked", handle)
            self.assertEqual(mp.status()["residency"]["hits"], before)
        finally:
            other.close()
        with patch.dict(os.environ, {"MA_RESIDENCY_BYTES": "1"}):
            ma.take(output, [1])
            self.assertLessEqual(_residency.resident_bytes(), 1)
        self.assertEqual(ma.take(output, [0]).to_pylist(), [7])
