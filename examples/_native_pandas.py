"""Checkout-only glue for the pandas examples, not a supported pandas backend.

Reuse the benchmark's C ABI declarations. Inputs are owned native snapshots;
outputs use the native Arrow stream and retain pandas metadata. Returned result
handles belong to the caller and must be released (imported handles belong to
the session). Only synchronous calls are used.
"""
import ctypes as c

import pandas as pd
import pyarrow as pa

from bench.s1.gpu_columns import (
    ArrowSchema, GPU, METAL_STORAGE, Native, Options, SortKey, TableInfo, load, release_export,
)


class ArrowArrayStream(c.Structure):
    _fields_ = [(name, c.c_void_p) for name in
                ("get_schema", "get_next", "get_last_error", "release", "private_data")]


class Session(Native):
    def __init__(self, lib=None, storage=METAL_STORAGE, memory_limit=2 << 30, poison=False):
        self.lib, self.inputs, self.context = lib if lib is not None else load(), [], None
        self._empty_frames = {}
        for name, args in {
            "ma_table_export_stream": [c.c_void_p, c.POINTER(ArrowArrayStream)],
            "ma_column_export_schema": [c.c_void_p, c.POINTER(ArrowSchema)],
        }.items():
            function = getattr(self.lib, name)
            function.argtypes, function.restype = args, c.c_int
        options = Options(c.sizeof(Options), 1, storage, int(poison), memory_limit, 0)
        handle = c.c_void_p()
        status = self.lib.ma_context_create(c.byref(options), c.byref(handle))
        if status:
            raise RuntimeError(f"ma_context_create failed: status {status}")
        self.context = handle.value

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self.context is not None:
            super().close()
            self.inputs.clear()
            self.context = None

    def from_pandas(self, frame):
        # A metadata-only RangeIndex becomes stale after row selection. Store
        # every index physically so the same GPU operation selects its labels.
        handle = self.table(pa.Table.from_pandas(frame, preserve_index=True))
        self._empty_frames[handle] = frame.iloc[:0].copy()
        return handle

    def table(self, table):
        # A zero-batch stream has no dictionary values. Keep an empty pandas
        # template (no row payloads) so empty selections retain categories and
        # index metadata, even when a take produces zero chunks.
        template = table.slice(0, 0).to_pandas()
        handle = super().table(table)
        self._empty_frames[handle] = template
        return handle

    def release(self, kind, handle):
        if kind == "table":
            self._empty_frames.pop(handle, None)
        super().release(kind, handle)

    def _selected(self, source, result):
        try:
            self._empty_frames[result] = self._empty_frames[source]
        except Exception:
            self.release("table", result)
            raise
        return result

    def import_mask(self, frame, mask):
        if not isinstance(mask, pd.Series) or not mask.index.equals(frame.index):
            raise ValueError("mask must be a Series with exactly the frame's index/order")
        if not pd.api.types.is_bool_dtype(mask.dtype):
            raise TypeError("mask must have a Boolean dtype")
        return self.chunked(pa.chunked_array([pa.array(mask, type=pa.bool_())], type=pa.bool_()))

    def export_frame(self, handle):
        info = TableInfo(c.sizeof(TableInfo), 1)
        self.check(self.lib.ma_table_get_info(handle, c.byref(info)))
        if info.num_rows == 0:
            return self._empty_frames[handle].copy()
        stream = ArrowArrayStream()
        self.check(self.lib.ma_table_export_stream(handle, c.byref(stream)))
        try:
            with pa.RecordBatchReader._import_from_c(c.addressof(stream)) as reader:
                return reader.read_all().to_pandas()
        finally:
            release_export(stream)

    def take(self, table, indices, execution=GPU):
        result = c.c_void_p()
        self.check(self.lib.ma_table_take(self.context, table, indices, execution, c.byref(result)))
        return self._selected(table, result.value)

    def filter(self, table, mask, execution=GPU):
        result = c.c_void_p()
        # pandas Boolean indexing treats a missing mask entry as False.
        self.check(self.lib.ma_table_filter(self.context, table, mask, 0, execution, c.byref(result)))
        return self._selected(table, result.value)

    def sort(self, table, keys, execution=GPU, na_position="last"):
        """Numeric/temporal sort keys only in this demo; sorts then gathers on device.

        keys holds (physical column index, ascending). These are Arrow ordering
        semantics: callers must not substitute pandas categorical code ordering.
        """
        if na_position not in ("first", "last"):
            raise ValueError("na_position must be 'first' or 'last'")
        orders = (SortKey * len(keys))(*(SortKey(index, 0 if asc else 1, 0) for index, asc in keys))
        positions, indices, result = c.c_void_p(), c.c_void_p(), c.c_void_p()
        schema = ArrowSchema()
        try:
            self.check(self.lib.ma_table_sort_indices(self.context, table, orders, len(keys),
                       0 if na_position == "last" else 1, execution, c.byref(positions)))
            # Retain the native permutation as one chunk; do not copy it back
            # through Python before the gather.
            self.check(self.lib.ma_column_export_schema(positions, c.byref(schema)))
            self.check(self.lib.ma_chunked_create(self.context, c.byref(schema),
                       (c.c_void_p * 1)(positions.value), 1, c.byref(indices)))
            self.check(self.lib.ma_table_take(self.context, table, indices, execution, c.byref(result)))
            return self._selected(table, result.value)
        finally:
            release_export(schema)
            self.release("chunked", indices.value)
            self.release("column", positions.value)
