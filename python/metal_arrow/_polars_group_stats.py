"""Shared native group result conversion without the public group-by API."""

import ctypes as c

import polars as pl


def _run_group_stats(context, resources, native, arguments, outputs):
    """Call a native operation returning the four owned group-stat columns."""
    handles = {op: c.c_void_p() for op in ("key", "len", "count", "sum")}
    context.check(native(context.handle, *arguments, *(c.byref(handle) for handle in handles.values())))
    for handle in handles.values():
        resources.callback(context.release, "column", handle.value)
    columns = {}
    for op in dict.fromkeys(outputs.values()):
        column = pl.from_arrow(context.export_column(handles[op].value), rechunk=False)
        if op in ("len", "count") and column.dtype != pl.get_index_type():
            column = column.cast(pl.get_index_type())
        columns[op] = column
    return pl.DataFrame([columns[op].rename(name) for name, op in outputs.items()])
