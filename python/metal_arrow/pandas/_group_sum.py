"""SeriesGroupBy.sum on a single in-frame Arrow int64 key for the pinned pandas versions."""
from functools import wraps

import pandas as pd
import pyarrow as pa
from pandas.core.groupby.generic import SeriesGroupBy
from pandas.core.groupby.ops import BaseGrouper
from pandas.core.util.numba_ import maybe_use_numba

from .. import _ffi, relational
from . import _patch, _routing


def _wrap(original):
    @wraps(original)
    def sum_(self, numeric_only=False, min_count=0, skipna=True, engine=None, engine_kwargs=None):
        def stock():
            return original(self, numeric_only=numeric_only, min_count=min_count, skipna=skipna,
                            engine=engine, engine_kwargs=engine_kwargs)

        reason = _routing.fallback_reason("group_sum", len(self.obj))
        if reason:
            return _patch._fallback("group_sum", reason, stock)
        if len(self.obj) >= 1 << 32:
            return _patch._fallback("group_sum", "row count exceeds GPU range", stock)
        if (numeric_only is not False or type(min_count) is not int or min_count != 0 or skipna is not True
                or engine is not None or engine_kwargs is not None or maybe_use_numba(engine)):
            return _patch._fallback("group_sum", "sum options", stock)
        grouper = self._grouper
        if (type(self) is not SeriesGroupBy or type(self.obj) is not pd.Series
                or self.sort is not False or self.dropna is not True or self.as_index is not True
                or self.level is not None or type(self.keys) is not str or type(self._selection) is not str
                or self.keys == self._selection or type(grouper) is not BaseGrouper or len(grouper.groupings) != 1):
            return _patch._fallback("group_sum", "groupby layout/options", stock)
        grouping = grouper.groupings[0]
        if (not grouping.in_axis or grouping._sort is not False or grouping._dropna is not True
                or type(grouping.obj) is not pd.DataFrame or grouping.level is not None):
            return _patch._fallback("group_sum", "grouping key", stock)
        keys, values = grouping.grouping_vector, self.obj.array
        if (type(keys) is not pd.arrays.ArrowExtensionArray or type(values) is not pd.arrays.ArrowExtensionArray
                or keys.dtype.pyarrow_dtype != pa.int64() or values.dtype.pyarrow_dtype != pa.int64()):
            return _patch._fallback("group_sum", "requires Arrow int64 keys and values", stock)
        if "_codes_and_uniques" in getattr(grouping, "_cache", {}):
            # A caller may have retained the groupby, accessed its groups, then
            # mutated an input alias. Its original pandas grouping still applies.
            return _patch._fallback("group_sum", "previously factorized grouper", stock)

        def native():
            table = pa.Table.from_arrays([keys._pa_array, values._pa_array], names=["key", "value"])
            execution = {None: None, _ffi.CPU: "cpu", _ffi.GPU: "gpu", _ffi.AUTO: "auto"}[_routing.config.execution]
            groups = relational.group_sum(table, "key", "value", overflow="wrap", execution=execution)
            # pandas materializes/caches the group index and row codes on the
            # first aggregation. Preserve that behavior for later calls on this
            # groupby, including after a writable Arrow buffer changes.
            index = grouper.result_index
            result = pd.Series(pd.arrays.ArrowExtensionArray(groups.column(1)), index=index, name=self.obj.name)
            return result.__finalize__(self.obj, method="groupby")

        return _patch._run("group_sum", native, stock)

    return sum_


HOOK = (SeriesGroupBy, "sum", _wrap, ("self", "numeric_only", "min_count", "skipna", "engine", "engine_kwargs"))
