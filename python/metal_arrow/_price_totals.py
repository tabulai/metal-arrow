"""Private Metal reductions for projected fixed-point sales data."""

import ctypes as c

import pyarrow as pa

from . import _ffi as f
from ._table import table
from .parquet import _plugin


def try_discount_total(items, first_day, end_day, min_rate, max_rate, units_limit):
    """Sum price times discount inside the day, rate and quantity windows.

    Expects day, discount, quantity and price columns, in that order.
    Return None when the caller should run the general expression plan.
    A successful reduction with no matches has one null revenue value.
    """
    ctx = items.context
    bounds = (first_day, end_day, min_rate, max_rate, units_limit)
    if not ctx.metal or any(type(v) is not int or not -(1 << 31) <= v < 1 << 31 for v in bounds):
        return None
    reduce = getattr(_plugin(ctx.lib), "metal_arrow_discount_total", None)
    if reduce is None:
        return None
    reduce.argtypes = [c.c_void_p, c.c_void_p, *([c.c_int32] * 5), c.POINTER(c.c_int64), c.POINTER(c.c_uint32)]
    reduce.restype = c.c_int
    total, count = c.c_int64(), c.c_uint32()
    with ctx.borrow() as handle:
        status = reduce(handle, items._handle, *bounds, c.byref(total), c.byref(count))
        if status == f.ENOTSUP:
            return None
        ctx.check(status)
    return pa.table({"revenue": pa.array([total.value if count.value else None], type=pa.int64())})


def try_price_totals(items, cutoff):
    """Sum units, cents, discounted prices, charges and discount points.

    Inputs in order are day, two category codes (3 by 2), units, price,
    discount and tax. Both rates use percentage points. A rejected layout
    or value returns None so the caller can use its general expression plan.
    """
    ctx = items.context
    if not ctx.metal or not -(1 << 31) <= cutoff < (1 << 31):
        return None
    reduce = getattr(_plugin(ctx.lib), "metal_arrow_price_totals", None)
    if reduce is None:
        return None
    reduce.argtypes = [c.c_void_p, c.c_void_p, c.c_int32, c.POINTER(c.c_int64), c.c_uint32]
    reduce.restype = c.c_int
    names = ("sum_qty", "sum_base_price", "sum_disc_price", "sum_charge", "sum_discount", "count_order")
    totals = (c.c_int64 * (6 * len(names)))()
    with ctx.borrow() as handle:
        status = reduce(handle, items._handle, cutoff, totals, len(totals))
        if status == f.ENOTSUP:
            return None
        ctx.check(status)
    codes = [i for i in range(6) if totals[(i + 1) * len(names) - 1]]
    columns = {"code": pa.array(codes, type=pa.int64())}
    for j, name in enumerate(names):
        columns[name] = pa.array([totals[i * len(names) + j] for i in codes], type=pa.int64())
    return table(pa.table(columns), context=ctx)
