"""Private sparse reduction for two-column scans with clustered integer keys."""

import ctypes as c

from . import _ffi as f
from ._table import Table
from .parquet import _plugin
from .relational import col


def ordered_sum_gt(table, threshold):
    """Group the second column by the first, keeping sums above threshold."""
    key, value = table.column_names
    ctx = table.context
    reduce = getattr(_plugin(ctx.lib), "metal_arrow_ordered_sum_gt", None)
    if reduce is not None and type(threshold) is int and -(1 << 63) <= threshold < 1 << 63:
        reduce.argtypes = [c.c_void_p, c.c_void_p, c.c_int64, c.POINTER(c.c_void_p)]
        reduce.restype = c.c_int
        out = c.c_void_p()
        with ctx.borrow() as handle:
            status = reduce(handle, table._handle, threshold, c.byref(out))
            if status != f.ENOTSUP:
                ctx.check(status)
                return Table._from_handle(ctx, out.value)
    return table.groupby(key, order="sorted").sum(value).filter(col(value) > threshold)
