"""Boolean frame selection for Arrow int64 payloads on the pinned pandas versions."""
import ctypes as c
from contextlib import ExitStack
from functools import wraps

import pandas as pd
import pyarrow as pa
from pandas.core.indexing import check_bool_indexer

from .._context import get_context
from ..relational import _acquire, _native
from . import _patch, _routing


def _gather(frame, arrays, positions):
    row_index = frame.index.take(positions)
    context = get_context()
    take = _native(context, "ma_table_take")
    results = {}
    with context.lock, ExitStack() as resources:
        columns = [_acquire(context, resources, array._pa_array) for array in arrays]
        table = context.table_create(columns, len(frame))
        resources.callback(context.release, "table", table)
        # A single selector chunk gives the same one-chunk Arrow arrays as
        # pandas' per-column take, even for an empty result.
        selector = _acquire(context, resources, pa.chunked_array([pa.array(positions, type=pa.int64())]))
        output = c.c_void_p()
        context.check(take(context.handle, table, selector, _patch._execution(context), c.byref(output)))
        resources.callback(context.release, "table", output.value)
        for i, array in enumerate(arrays):
            selected = c.c_void_p()
            context.check(context.lib.ma_table_get_column(output, i, c.byref(selected)))
            data = _patch._export(context, selected.value, array._pa_array.type)
            results[i] = pd.arrays.ArrowExtensionArray(data)
    result = pd.DataFrame(results, index=row_index, copy=False)
    result.columns = frame.columns.copy(deep=False)
    return result.__finalize__(frame, method="take")


def _wrap(original):
    @wraps(original)
    def frame_filter(self, key):
        stock = lambda: original(self, key)
        if type(self) is not pd.DataFrame or type(key) is not pd.Series:
            return _patch._fallback("frame_filter", "frame or mask type", stock)
        reason = _routing.fallback_reason("frame_filter", len(self))
        if reason:
            return _patch._fallback("frame_filter", reason, stock)
        if len(self) >= 1 << 32:
            return _patch._fallback("frame_filter", "row count exceeds GPU range", stock)
        if type(self.index) not in (pd.Index, pd.RangeIndex) or type(self.columns) is not pd.Index:
            return _patch._fallback("frame_filter", "index type", stock)
        if not self.columns.is_unique or not len(self.columns):
            return _patch._fallback("frame_filter", "column labels", stock)
        if not key.index.equals(self.index):
            # Stock emits its reindexing warning and handles label errors.
            return _patch._fallback("frame_filter", "unaligned mask", stock)
        mask = key.array
        if type(mask) is not pd.arrays.ArrowExtensionArray or mask._pa_array.type != pa.bool_():
            return _patch._fallback("frame_filter", "mask dtype", stock)
        arrays = [self._get_column_array(i) for i in range(len(self.columns))]
        if any(type(array) is not pd.arrays.ArrowExtensionArray or array._pa_array.type != pa.int64()
               for array in arrays):
            return _patch._fallback("frame_filter", "payload dtype", stock)
        # Match pandas' handling of nullable masks, including its behavior
        # when an external owner has changed bitmap bytes. Share positions
        # between the pandas index and the single native table gather.
        mask = check_bool_indexer(self.index, key)
        if mask.all():
            return _patch._fallback("frame_filter", "all rows selected", lambda: self.copy(deep=False))
        positions = mask.nonzero()[0]
        del mask  # Release the expanded Boolean bytes before reserving native outputs.
        return _patch._run("frame_filter", lambda: _gather(self, arrays, positions), stock)

    return frame_filter


HOOK = (pd.DataFrame, "_getitem_bool_array", _wrap, ("self", "key"))
