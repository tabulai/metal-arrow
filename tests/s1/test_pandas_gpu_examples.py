"""Pandas examples must preserve semantics and prove actual GPU execution.

These are correctness tests, not performance claims. The example bridge is
checkout-only ctypes glue; pandas itself is not patched or globally accelerated.
Missing native builds fail configuration. Only GPU-dependent tests skip when
the explicitly probed build has no Metal support.
"""
import ctypes as c
import gc
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
import pyarrow as pa

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples._native_pandas import Session
from examples.pandas_gpu import make_frame, run_case
from bench.s1.gpu_columns import CPU, GPU, CPU_STORAGE, METAL_STORAGE, load

AUTO = 3
GPU_COUNTERS = ("gpu_operations", "gpu_command_buffers", "gpu_dispatches", "gpu_time_ns")


def frame_fixture():
    """Only GPU-selectable payloads; categorical text is moved by codes."""
    frame = pd.DataFrame({
        "key": pd.array([3, None, 1, 1, 3, None, 1, 3], dtype="Int64"),
        "value": np.array([2.0, 4.0, -0.0, +0.0, 2.0, np.nan, -0.0, 1.0]),
        "flag": pd.array([True, None, False, True, None, False, True, True], dtype="boolean"),
        "label": pd.Categorical(["東京", "β", None, "", "東京", "β", "", "東京"],
                                categories=["β", "東京", ""], ordered=True),
        "when": pd.to_datetime(["2024-01-01", None, "2024-01-03", "2024-01-04",
                                "2024-01-05", "2024-01-06", "2024-01-07", "2024-01-08"],
                               utc=True).tz_convert("Asia/Tokyo"),
        "arrow_int": pd.array([4, None, 6, 7, 8, 9, 10, 11], dtype=pd.ArrowDtype(pa.int32())),
        "ordinal": np.arange(8, dtype=np.int64),
    }, index=pd.Index([20, 10, 20, 30, 10, 40, 30, 20], name="row"))
    return frame


def independently_chunked(frame):
    table = pa.Table.from_pandas(frame, preserve_index=True)
    columns = []
    for index, column in enumerate(table.columns):
        array = column.combine_chunks()
        pivot = 1 + index % (len(frame) - 1)
        columns.append(pa.chunked_array([array.slice(0, 0), array.slice(0, pivot),
                                        array.slice(pivot, 0), array.slice(pivot)], type=array.type))
    return pa.Table.from_arrays(columns, schema=table.schema)


class PandasGPUExampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = load()
        cls.lib.ma_buffer_zeros.argtypes = [c.c_void_p, c.c_uint64, c.POINTER(c.c_void_p)]
        cls.lib.ma_buffer_zeros.restype = c.c_int
        cls.lib.ma_buffer_release.argtypes = [c.c_void_p]
        cls.lib.ma_buffer_release.restype = None
        with Session(cls.lib, storage=METAL_STORAGE) as session:
            probe = c.c_void_p()
            status = cls.lib.ma_buffer_zeros(session.context, 8, c.byref(probe))
            cls.lib.ma_buffer_release(probe.value)
            if status not in (0, 2):
                raise AssertionError(f"Metal availability probe failed with status {status}")
            cls.metal = status == 0

    def require_gpu(self):
        if not self.metal:
            self.skipTest("native build has no Metal support; forced GPU refusals remain tested")

    def session(self, storage=METAL_STORAGE):
        return Session(self.lib, storage=storage, poison=True)

    def call_frame(self, session, operation, *args, execution=GPU, dispatched=True, **kwargs):
        before = session.counters()
        handle = operation(*args, execution=execution, **kwargs)
        try:
            after = session.counters()
            if execution == GPU and dispatched:
                for name in GPU_COUNTERS[:3]:
                    self.assertGreater(getattr(after, name), getattr(before, name), name)
            elif execution != GPU:
                for name in GPU_COUNTERS:
                    self.assertEqual(getattr(after, name), getattr(before, name), name)
            return session.export_frame(handle)
        finally:
            session.release("table", handle)

    def assert_frame(self, actual, expected):
        pd.testing.assert_frame_equal(actual, expected)
        # Equality alone treats signed zeros as equal; selection must retain bits.
        if "value" in expected:
            left, right = actual["value"].to_numpy(), expected["value"].to_numpy()
            valid = ~np.isnan(right)
            np.testing.assert_array_equal(left[valid].view(np.uint64), right[valid].view(np.uint64))

    def test_take_preserves_range_duplicate_named_and_numeric_multiindex(self):
        self.require_gpu()
        indices = [7, 0, 7, 2, 3]
        labels = [pd.RangeIndex(8), pd.Index([20, 10, 20, 30, 10, 40, 30, 20], name="row"),
                  pd.MultiIndex.from_arrays([[2, 1, 2, 3, 1, 4, 3, 2],
                                             [8, 7, 8, 6, 5, 4, 3, 8]], names=["group", "item"])]
        for index in labels:
            with self.subTest(index=type(index).__name__), self.session() as session:
                frame = frame_fixture().set_axis(index)
                table = session.from_pandas(frame)
                positions = session.chunked(pa.chunked_array([[7], [], [0, 7], [2, 3]], pa.int32()))
                self.assertEqual(session.counters().gpu_dispatches, 0, "import is storage, not compute")
                actual = self.call_frame(session, session.take, table, positions)
                self.assert_frame(actual, frame.iloc[indices])

    def test_filter_nullable_mask_across_independent_and_empty_chunks(self):
        self.require_gpu()
        frame = frame_fixture()
        mask = pd.Series(pd.array([True, None, False, True, False, None, True, True], dtype="boolean"),
                         index=frame.index)
        with self.session() as session:
            table = session.table(independently_chunked(frame))
            selection = session.chunked(pa.chunked_array([[True], [], [None, False, True, False],
                                                         [None, True, True]], pa.bool_()))
            actual = self.call_frame(session, session.filter, table, selection)
            self.assert_frame(actual, frame.loc[mask.fillna(False)])

    def test_import_mask_accepts_exact_index_and_nullable_boolean(self):
        self.require_gpu()
        frame = frame_fixture()
        mask = pd.Series(pd.array([True, None, False, True, False, None, False, True], dtype="boolean"),
                         index=frame.index)
        with self.session() as session:
            table, selection = session.from_pandas(frame), session.import_mask(frame, mask)
            actual = self.call_frame(session, session.filter, table, selection)
            self.assert_frame(actual, frame.loc[mask.fillna(False)])

    def test_import_mask_rejects_alignment_and_non_boolean_errors(self):
        frame = frame_fixture()
        with self.session(CPU_STORAGE) as session:
            masks = [pd.Series([True] * len(frame), index=frame.index[::-1]),
                     pd.Series([True] * len(frame), index=np.arange(len(frame))),
                     pd.Series([True] * (len(frame) - 1), index=frame.index[:-1]),
                     np.ones(len(frame), dtype=bool)]
            for mask in masks:
                with self.subTest(mask=type(mask).__name__), self.assertRaises(ValueError):
                    session.import_mask(frame, mask)
            with self.assertRaises(TypeError):
                session.import_mask(frame, pd.Series(np.ones(len(frame)), index=frame.index))

    def test_import_mask_empty_arrow_boolean_retains_boolean_type(self):
        # PyArrow can expose this Series as a zero-chunk ChunkedArray rather
        # than one Boolean Array. Inference must not turn it into null type.
        frame = make_frame(0, backend="arrow")
        mask = pd.Series(pd.array([], dtype=pd.ArrowDtype(pa.bool_())), index=frame.index)
        with self.session(CPU_STORAGE) as session:
            table, selection = session.from_pandas(frame), session.import_mask(frame, mask)
            actual = self.call_frame(session, session.filter, table, selection, execution=CPU)
            pd.testing.assert_frame_equal(actual, frame.loc[mask])

    def test_sort_numeric_keys_is_stable_with_nulls_and_mixed_directions(self):
        self.require_gpu()
        frame = frame_fixture()
        with self.session() as session:
            table = session.table(independently_chunked(frame))
            for ascending, na_position in (([True, False], "last"), ([False, True], "first"),
                                           ([True, True], "first"), ([False, False], "last")):
                with self.subTest(ascending=ascending, na_position=na_position):
                    actual = self.call_frame(session, session.sort, table,
                                             [(0, ascending[0]), (1, ascending[1])], na_position=na_position)
                    expected = frame.sort_values(["key", "value"], ascending=ascending,
                                                 na_position=na_position, kind="stable")
                    self.assert_frame(actual, expected)

    def test_sort_temporal_key_and_equal_rows_preserves_order(self):
        self.require_gpu()
        frame = frame_fixture()
        frame["when"] = frame["when"].where(frame["ordinal"] % 2 != 0, frame["when"].iloc[0])
        with self.session() as session:
            table = session.from_pandas(frame)
            actual = self.call_frame(session, session.sort, table, [(4, False)], na_position="first")
            self.assert_frame(actual, frame.sort_values("when", ascending=False, na_position="first", kind="stable"))

    def test_all_false_and_empty_selection_keep_schema_and_index(self):
        self.require_gpu()
        frame = frame_fixture()
        with self.session() as session:
            table = session.from_pandas(frame)
            selection = session.chunked(pa.chunked_array([[], [False] * len(frame), []], pa.bool_()))
            actual = self.call_frame(session, session.filter, table, selection)
            self.assert_frame(actual, frame.iloc[:0])
            positions = session.chunked(pa.chunked_array([[], []], pa.int64()))
            actual = self.call_frame(session, session.take, table, positions, dispatched=False)
            self.assert_frame(actual, frame.iloc[:0])

    def test_empty_input_all_operations_preserve_empty_frame(self):
        self.require_gpu()
        frame = frame_fixture().iloc[:0]
        with self.session() as session:
            table = session.from_pandas(frame)
            positions = session.chunked(pa.chunked_array([], type=pa.int64()))
            selection = session.chunked(pa.chunked_array([], type=pa.bool_()))
            calls = [(session.take, (table, positions)), (session.filter, (table, selection)),
                     (session.sort, (table, [(0, True)]))]
            for operation, arguments in calls:
                with self.subTest(operation=operation.__name__):
                    self.assert_frame(self.call_frame(session, operation, *arguments, dispatched=False), frame)

    def test_import_is_owned_snapshot_and_export_outlives_session(self):
        self.require_gpu()
        frame = frame_fixture()
        expected = frame.iloc[[7, 2, 0]].copy(deep=True)
        with self.session() as session:
            table = session.from_pandas(frame)
            positions = session.chunked(pa.chunked_array([[7, 2, 0]], pa.int64()))
            frame.loc[:, "value"] = 123.0
            frame.loc[:, "key"] = 999
            actual = self.call_frame(session, session.take, table, positions)
        gc.collect()
        self.assert_frame(actual, expected)

    def test_cpu_and_auto_on_metal_storage_do_not_dispatch(self):
        self.require_gpu()
        frame = frame_fixture()
        with self.session() as session:
            table = session.from_pandas(frame)
            positions = session.chunked(pa.chunked_array([[3, 0, 3]], pa.int64()))
            for execution in (CPU, AUTO):
                with self.subTest(execution=execution):
                    self.assert_frame(self.call_frame(session, session.take, table, positions,
                                                      execution=execution), frame.iloc[[3, 0, 3]])
            self.assertEqual(session.counters().gpu_dispatches, 0)

    def test_cpu_storage_rejects_gpu_and_cpu_route_still_works(self):
        frame = frame_fixture()
        with self.session(CPU_STORAGE) as session:
            table = session.from_pandas(frame)
            positions = session.chunked(pa.chunked_array([[3, 0]], pa.int64()))
            selection = session.chunked(pa.chunked_array([[True] + [False] * 7], pa.bool_()))
            calls = [(session.take, (table, positions)), (session.filter, (table, selection)),
                     (session.sort, (table, [(0, True)]))]
            for operation, arguments in calls:
                with self.subTest(operation=operation.__name__), self.assertRaisesRegex(RuntimeError, r"status 2:"):
                    operation(*arguments, execution=GPU)
            self.assert_frame(self.call_frame(session, session.take, table, positions, execution=CPU), frame.iloc[[3, 0]])

    def test_invalid_positional_indices_and_variable_width_gpu_payload_reject(self):
        self.require_gpu()
        frame = frame_fixture()
        with self.session() as session:
            table = session.from_pandas(frame)
            for indices in ([-1], [len(frame)]):
                positions = session.chunked(pa.chunked_array([indices], pa.int64()))
                with self.subTest(indices=indices), self.assertRaisesRegex(RuntimeError, r"status 1:"):
                    session.take(table, positions)
            strings = pd.DataFrame({"text": ["東京", "β"]})
            string_table = session.from_pandas(strings)
            positions = session.chunked(pa.chunked_array([[1]], pa.int64()))
            self.assert_frame(self.call_frame(session, session.take, string_table, positions), strings.iloc[[1]])
            fixed_list_table = session.table(pa.table({"items": pa.array([[1, 2], [3, 4]], pa.list_(pa.int64(), 2))}))
            with self.assertRaisesRegex(RuntimeError, r"status 2:"):
                session.take(fixed_list_table, positions)
            with self.assertRaisesRegex(RuntimeError, r"status 2:"):
                session.sort(string_table, [(0, True)])
            self.assert_frame(self.call_frame(session, session.take, table, positions), frame.iloc[[1]])

    def test_cli_empty_arrow_cases_keep_semantics_without_requiring_dispatch(self):
        self.require_gpu()
        frame, positions = make_frame(0, backend="arrow"), np.array([], dtype=np.int64)
        for case in ("take", "filter", "sort"):
            with self.subTest(case=case):
                report = run_case(frame, case, positions, repeat=1, memory_limit=64 << 20)
                self.assertEqual((report["input_rows"], report["output_rows"]), (0, 0))
                self.assertTrue(report["pandas_equal"])
                self.assertEqual(report["native_cpu_resident"]["verified_call_counters"]["gpu_dispatches"], 0)

    def test_cli_single_row_take_can_have_no_selected_rows(self):
        self.require_gpu()
        # The CLI chooses rows // 2 take positions. A nonempty source does
        # not imply any GPU work when that position array is empty.
        for backend in ("nullable", "arrow"):
            with self.subTest(backend=backend):
                report = run_case(make_frame(1, backend), "take", np.array([], dtype=np.int64),
                                  repeat=1, memory_limit=64 << 20)
                self.assertEqual((report["input_rows"], report["output_rows"]), (1, 0))
                self.assertTrue(report["pandas_equal"])


if __name__ == "__main__":
    unittest.main()
