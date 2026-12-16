"""Private Metal fast path for a filtered count followed by a left join."""

import ctypes as c

import pyarrow as pa

from . import _ffi as f
from .parquet import _plugin


def try_customer_counts(orders, customers):
    """Return the distribution of qualifying orders per customer, or None.

    Orders contain an int64 customer key and a Boolean exclusion predicate.
    The customer table contains a single int64 primary key. The kernels
    check for dense, 1-based keys and fewer than 256 orders per customer.
    """
    ctx = orders.context
    if not ctx.metal or customers.context is not ctx:
        return None
    reduce = getattr(_plugin(ctx.lib), "metal_arrow_customer_counts", None)
    if reduce is None:
        return None
    reduce.argtypes = [c.c_void_p, c.c_void_p, c.c_void_p, c.POINTER(c.c_uint32), c.c_uint32]
    reduce.restype = c.c_int
    bins = (c.c_uint32 * 256)()
    with ctx.borrow() as handle:
        status = reduce(handle, orders._handle, customers._handle, bins, len(bins))
        if status == f.ENOTSUP:
            return None
        ctx.check(status)
    # At most 256 bins reach the CPU. Break frequency ties by descending count.
    rows = sorted(((freq, n) for n, freq in enumerate(bins) if freq), reverse=True)
    return pa.table({"c_count": pa.array([n for _, n in rows], pa.int64()),
                     "custdist": pa.array([freq for freq, _ in rows], pa.int64())})
