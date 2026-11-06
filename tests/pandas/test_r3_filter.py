"""DataFrame boolean-index pilot parity against unpatched pandas."""
from pathlib import Path
import sys
import unittest
import warnings
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import metal_arrow.pandas as mp
from metal_arrow import _residency
from metal_arrow.pandas import _routing
from r4_pilot_test_support import staged_pilot


def arrow(chunks, dtype=pa.int64()):
    return pd.arrays.ArrowExtensionArray(pa.chunked_array(chunks, type=dtype))


class FrameFilterTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(staged_pilot())
        mp.enable(operations=["frame_filter"], min_rows=0, strict=True)
        if mp.status()["relational_hooks"].get("frame_filter") != "installed":
            self.skipTest("version, hardware or native library outside the pandas pilot")
        mp.reset_stats()

    def parity(self, frame, key):
        with mp.disabled():
            expected = frame[key]
        actual = frame[key]
        pd.testing.assert_frame_equal(actual, expected, check_exact=True, check_index_type=True)
        self.assertEqual(actual.attrs, expected.attrs)
        self.assertEqual(actual.flags.allows_duplicate_labels, expected.flags.allows_duplicate_labels)
        for i in range(len(frame.columns)):
            left, right = actual._get_column_array(i), expected._get_column_array(i)
            if isinstance(right, pd.arrays.ArrowExtensionArray):
                self.assertEqual([len(a) for a in left._pa_array.chunks], [len(a) for a in right._pa_array.chunks])
        return actual

    def test_shared_selection_and_metadata(self):
        residency = patch.dict("os.environ", {"MA_RESIDENCY_BYTES": str(1 << 20)})
        residency.start()
        self.addCleanup(residency.stop)
        index = pd.RangeIndex(22, 36, 2, name="source")
        frame = pd.DataFrame({"b": arrow([[1, None], [], [3, 4, 5, None, 7]]),
                              "a": arrow([[31], [32, None, 34, 35, 36], [37]])}, index=index)
        frame.columns.name = "measure"
        frame.attrs["origin"] = {"version": [1]}
        frame.flags.allows_duplicate_labels = False
        key = pd.Series(arrow([[False, True, None, False], [True, False, True]], pa.bool_()), index=index)
        result = self.parity(frame, key)
        self.assertEqual(mp.status()["calls"]["frame_filter"]["native"], 1)
        if mp.status()["native"]["metal_storage"] and _routing.config.execution in (None, 2):
            self.assertGreater(mp.status()["calls"]["frame_filter"]["gpu_dispatches"], 0)
        result.attrs["origin"]["version"].append(2)
        result.columns.name = "changed"
        self.assertEqual(frame.attrs["origin"]["version"], [1])
        self.assertEqual(frame.columns.name, "measure")
        # A new mask over the exact exported arrays should reuse them both.
        before = _residency.stats["hits"]
        self.parity(result, pd.Series(arrow([[True, False, True]], pa.bool_()), index=result.index))
        self.assertEqual(_residency.stats["hits"] - before, 2)

    def test_all_or_no_rows(self):
        frame = pd.DataFrame({"a": arrow([[1], [], [2, 3]])})
        all_rows = self.parity(frame, pd.Series(arrow([[True, True, True]], pa.bool_())))
        self.assertEqual(mp.status()["calls"]["frame_filter"].get("native", 0), 0)
        self.assertEqual([a.buffers()[1].address for a in all_rows["a"].array._pa_array.chunks if len(a)],
                         [a.buffers()[1].address for a in frame["a"].array._pa_array.chunks if len(a)])
        for bits in ([False, False, False], [None, None, None]):
            result = self.parity(frame, pd.Series(arrow([bits], pa.bool_())))
            self.assertEqual([len(a) for a in result["a"].array._pa_array.chunks], [0])
        self.assertEqual(mp.status()["calls"]["frame_filter"]["native"], 2)
        self.parity(frame.iloc[:0], pd.Series(arrow([[]], pa.bool_())))

    def test_writable_mask_and_payload_aliases(self):
        values = np.arange(4, dtype=np.int64)
        bits = bytearray([0b0101])
        bitmap = pa.Array.from_buffers(pa.bool_(), 4, [None, pa.py_buffer(bits)])
        key = pd.Series(pd.arrays.ArrowExtensionArray(bitmap))
        frame = pd.DataFrame({"a": pd.arrays.ArrowExtensionArray(pa.array(values))})
        first = self.parity(frame, key)
        values[:] += 50
        bits[0] = 0b1010
        self.assertEqual(self.parity(frame, key)["a"].tolist(), [51, 53])
        self.assertEqual(first["a"].tolist(), [0, 2])
        self.assertEqual(mp.status()["calls"]["frame_filter"]["native"], 2)

        # Normalizing with pandas observes a cached zero null_count the way
        # pandas does even when an external owner changes the physical bits.
        valid = bytearray([0b1111])
        bitmap = pa.Array.from_buffers(pa.bool_(), 4, [pa.py_buffer(valid), pa.py_buffer(bits)], null_count=-1)
        key = pd.Series(pd.arrays.ArrowExtensionArray(bitmap))
        self.assertEqual(key.array._pa_array.null_count, 0)
        valid[0] = 0
        self.parity(frame, key)
        self.assertEqual(mp.status()["calls"]["frame_filter"]["native"], 3)

    def test_fallback_labels_warnings_and_reentrancy(self):
        frame = pd.DataFrame({"x": arrow([[1, 2], [3]])}, index=["a", "a", "b"])
        key = pd.Series(arrow([[True, False, True]], pa.bool_()), index=frame.index)
        self.parity(frame, key)
        with _routing.bypass():
            self.parity(frame, key)
        self.parity(frame, np.array([True, False, True]))
        self.parity(frame.astype("int64"), key)
        duplicate = pd.concat([frame, frame], axis=1)
        self.parity(duplicate, key)
        key.index = ["b", "c", "d"]
        for enabled in (False, True):
            _routing.config.enabled = enabled
            with warnings.catch_warnings(record=True) as log, self.assertRaises(pd.errors.IndexingError):
                warnings.simplefilter("always")
                frame[key]
            self.assertEqual([str(w.message) for w in log], ["Boolean Series key will be reindexed to match DataFrame index."])
        self.assertEqual(mp.status()["calls"]["frame_filter"]["native"], 1)

    def test_reordered_mask_and_specialized_row_indexes_keep_stock_labels(self):
        for index in (pd.Index(list("cab"), name="row"),
                      pd.CategoricalIndex(list("cab"), categories=list("dacb"), ordered=True, name="row"),
                      pd.MultiIndex.from_arrays([list("caa"), [1, 2, 3]], names=["label", "row"])):
            with self.subTest(index=type(index).__name__):
                frame = pd.DataFrame({"v": arrow([[2, 1, 3]])}, index=index)
                key = pd.Series(arrow([[True, False, True]], pa.bool_()), index=index).iloc[[2, 0, 1]]
                with warnings.catch_warnings(record=True) as seen:
                    warnings.simplefilter("always")
                    self.parity(frame, key)
                self.assertEqual([str(w.message) for w in seen],
                                 ["Boolean Series key will be reindexed to match DataFrame index."] * 2)
        self.assertEqual(mp.status()["calls"]["frame_filter"].get("native", 0), 0)

    def test_reordered_mask_uses_its_labels(self):
        frame = pd.DataFrame({"x": arrow([[10, 20]])}, index=["a", "b"])
        key = pd.Series(arrow([[True, False]], pa.bool_()), index=["b", "a"])
        with mp.disabled(), self.assertWarns(UserWarning) as stock:
            expected = frame[key]
        with self.assertWarns(UserWarning) as candidate:
            actual = frame[key]
        self.assertEqual(str(candidate.warning), str(stock.warning))
        pd.testing.assert_frame_equal(actual, expected)
        self.assertEqual(actual.index.tolist(), ["b"])
        self.assertIn("frame_filter: unaligned mask", mp.status()["fallback_reasons"])
