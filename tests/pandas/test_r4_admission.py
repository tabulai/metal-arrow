"""R4 bounded fallbacks and fragmented-input parity on each staged pandas lock."""
import ctypes
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pyarrow as pa
from pandas.core.reshape.merge import _MergeOperation

import metal_arrow.pandas as mp
from metal_arrow import _context, _ffi
from metal_arrow.pandas import _frame_filter, _group_sum, _left_join, _routing
from r4_pilot_test_support import staged_pilot


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(staged_pilot())
        mp.enable(operations=_routing.OPERATIONS, min_rows=0, strict=False)
        if set(mp.status()["relational_hooks"].values()) != {"installed"}:
            self.skipTest("requires all three pilot hooks on a pinned local stack")
        mp.reset_stats()

    def test_bounded_fallback_and_retry(self):
        from bench.pandas_dropin import p2_fixture

        # These frozen inputs qualify at ordinary thresholds. Refuse each
        # attempt through the actual allocator; then reuse the same context.
        fact, dim = p2_fixture.make_frames("1M", "arrow")
        with mp.disabled():
            stock = p2_fixture.run_pipeline(fact, dim)
        context = _context.Context(memory_limit=1 << 20)
        self.addCleanup(context.close)
        with patch.object(_context, "_context", context):
            result = p2_fixture.run_pipeline(fact, dim)
            pd.testing.assert_series_equal(result, stock, check_exact=True)
            status = mp.status()
            for op in _routing.RELATIONAL:
                self.assertEqual(status["calls"][op].get("native", 0), 0)
                self.assertTrue(any(k.startswith(f"{op}: native error: metal-arrow status {_ffi.EOOM}:")
                                    for k in status["fallback_reasons"]), status["fallback_reasons"])
            memory = _ffi.MemoryInfo(ctypes.sizeof(_ffi.MemoryInfo), 1)
            context.check(context.lib.ma_context_memory_info(context.handle, ctypes.byref(memory)))
            self.assertLessEqual(memory.peak_bytes, memory.limit_bytes)
            small = pd.DataFrame({"k": pd.array([5, 9, 5], dtype="int64[pyarrow]"),
                                  "v": pd.array([3, 7, 1], dtype="int64[pyarrow]")})
            self.assertEqual(small.groupby("k", sort=False)["v"].sum().tolist(), [4, 7])
            self.assertEqual(mp.status()["calls"]["group_sum"]["native"], 1)

    def test_oversized_logical_columns_delegate_before_allocation(self):
        # Arrow permits repeated chunks. A physically small, genuinely 2**32-row
        # frame reaches the actual size guards. Stop at pandas' original hook so
        # the test never asks pandas to materialize a multi-gigabyte output.
        one = pa.array(np.arange(1 << 20, dtype=np.int64))
        huge = pd.arrays.ArrowExtensionArray(pa.chunked_array([one] * 4096))
        frame = pd.DataFrame({"k": huge, "v": huge}, copy=False)
        self.assertEqual(len(frame), 1 << 32)
        tiny = frame.iloc[:2]
        mask = pd.Series(pd.array([True, False], dtype="bool[pyarrow]"))
        delegated = Mock(return_value=object())
        self.assertIs(_frame_filter._wrap(delegated)(frame, mask), delegated.return_value)
        grouped = tiny.groupby("k", sort=False)["v"]
        grouped.obj = frame["v"]
        self.assertIs(_group_sum._wrap(delegated)(grouped), delegated.return_value)
        for left, right in [(huge, tiny["k"].array), (tiny["k"].array, huge)]:
            merge = _MergeOperation(tiny, tiny, how="left", on="k", sort=False)
            merge.left_join_keys, merge.right_join_keys = [left], [right]
            self.assertIs(_left_join._wrap(delegated)(merge), delegated.return_value)
        self.assertEqual(delegated.call_count, 4)
        for op in _routing.RELATIONAL:
            self.assertEqual(mp.status()["calls"][op].get("native", 0), 0)

    def test_fragmented_skewed_pipeline_and_null_build_key(self):
        rng = np.random.default_rng(411)
        n = 8192
        def column(values, width):
            chunks = [pa.array(values[i:i + width], type=pa.int64()) for i in range(0, len(values), width)]
            return pd.arrays.ArrowExtensionArray(pa.chunked_array(chunks))

        fact = pd.DataFrame({"k": column([None, 42, *rng.integers(0, 2, n).tolist()], 17),
                             "v": column([7, None, *rng.integers(-20, 10, n).tolist()], 31)})
        dim = pd.DataFrame({"k": column([None, 1], 1), "region": column([314, 9], 2)})
        def stages():
            selected = fact[fact["v"] > 0]
            joined = selected.merge(dim, how="left", on="k", sort=False)
            return selected, joined, joined.groupby("region", sort=False)["v"].sum(min_count=0)

        with mp.disabled():
            reference = stages()
        mp.reset_stats()
        selected, joined, totals = stages()
        pd.testing.assert_frame_equal(selected, reference[0], check_exact=True)
        pd.testing.assert_frame_equal(joined, reference[1], check_exact=True)
        pd.testing.assert_series_equal(totals, reference[2], check_exact=True)
        for op in _routing.RELATIONAL:
            self.assertEqual(mp.status()["calls"][op].get("native", 0), 1)
