"""Private Metal fused Parquet-to-GPU query routes, one for each TPC-H query. They return None for tables that they decline."""

import ctypes as c
from pathlib import Path
import sys

import pyarrow as pa

from . import _ffi as f
from ._context import get_context
from ._table import table
from .parquet import _plugin


class _ArrowSchema(c.Structure):
    _fields_ = [
        ("format", c.c_char_p), ("name", c.c_char_p), ("metadata", c.c_char_p),
        ("flags", c.c_int64), ("n_children", c.c_int64), ("children", c.c_void_p),
        ("dictionary", c.c_void_p), ("release", c.c_void_p), ("private_data", c.c_void_p),
    ]


class _ArrowArray(c.Structure):
    _fields_ = [
        ("length", c.c_int64), ("null_count", c.c_int64), ("offset", c.c_int64),
        ("n_buffers", c.c_int64), ("n_children", c.c_int64), ("buffers", c.c_void_p),
        ("children", c.c_void_p), ("dictionary", c.c_void_p),
        ("release", c.c_void_p), ("private_data", c.c_void_p),
    ]


def _call_batch(ctx, fn_name, argtypes, args):
    if not ctx.metal:
        return None
    fn = getattr(_plugin(ctx.lib), fn_name, None)
    if fn is None:
        return None
    fn.argtypes = [c.c_void_p, *argtypes, c.c_void_p, c.c_void_p]
    fn.restype = c.c_int
    schema = _ArrowSchema()
    array = _ArrowArray()
    with ctx.borrow() as handle:
        status = fn(handle, *args, c.byref(schema), c.byref(array))
        if status == f.ENOTSUP:
            return None
        ctx.check(status)
    batch = pa.RecordBatch._import_from_c(c.addressof(array), c.addressof(schema))
    return pa.Table.from_batches([batch])


def try_tpch_q01(root, cutoff_day):
    ctx = get_context()
    if not ctx.metal or not -(1 << 31) <= cutoff_day < (1 << 31):
        return None
    plugin = _plugin(ctx.lib)
    fn = getattr(plugin, "metal_arrow_tpch_q01_wide", None)
    wide = fn is not None
    if not wide:
        fn = getattr(plugin, "metal_arrow_tpch_q01", None)
    if fn is None:
        return None
    fn.argtypes = [c.c_void_p, c.c_char_p, c.c_int32, c.POINTER(c.c_int64), c.c_uint32]
    fn.restype = c.c_int
    names = ("sum_qty", "sum_base_price", "sum_disc_price", "sum_charge", "sum_discount", "count_order")
    totals = (c.c_int64 * (6 * len(names) * (2 if wide else 1)))()
    with ctx.borrow() as handle:
        status = fn(handle, str(Path(root)).encode(), cutoff_day, totals, len(totals))
        if status == f.ENOTSUP:
            return None
        ctx.check(status)
    if wide:
        raw = bytes(totals)
        totals = [int.from_bytes(raw[i:i + 16], sys.byteorder) for i in range(0, len(raw), 16)]
    codes = [i for i in range(6) if totals[(i + 1) * len(names) - 1]]
    columns = {"code": pa.array(codes, type=pa.int64())}
    for j, name in enumerate(names):
        values = [totals[i * len(names) + j] for i in codes]
        # Keep totals unscaled until the plan applies each column's scale.
        # At SF100 only sum_charge needs more than 63 value bits.
        dtype = pa.decimal128(38, 0) if any(v >= 1 << 63 for v in values) else pa.int64()
        columns[name] = pa.array(values, type=dtype)
    return table(pa.table(columns), context=ctx)


def try_tpch_q02(root, target_size, type_suffix, region_name):
    ctx = get_context()
    return _call_batch(
        ctx, "metal_arrow_tpch_q02",
        [c.c_char_p, c.c_int32, c.c_char_p, c.c_char_p],
        [str(Path(root)).encode(), target_size, type_suffix.encode(), region_name.encode()],
    )


def try_tpch_q03(root, segment, cutoff_day):
    ctx = get_context()
    return _call_batch(
        ctx, "metal_arrow_tpch_q03",
        [c.c_char_p, c.c_char_p, c.c_int32],
        [str(Path(root)).encode(), segment.encode(), cutoff_day],
    )


def try_tpch_q04(root, start_day, end_day, priorities):
    ctx = get_context()
    if not ctx.metal or len(priorities) != 5:
        return None
    fn = getattr(_plugin(ctx.lib), "metal_arrow_tpch_q04", None)
    if fn is None:
        return None
    fn.argtypes = [c.c_void_p, c.c_char_p, c.c_int32, c.c_int32, c.POINTER(c.c_int64)]
    fn.restype = c.c_int
    counts = (c.c_int64 * 5)()
    with ctx.borrow() as handle:
        status = fn(handle, str(Path(root)).encode(), start_day, end_day, counts)
        if status == f.ENOTSUP:
            return None
        ctx.check(status)
    idx = [i for i in range(5) if counts[i]]
    return pa.table({
        "o_orderpriority": pa.array([priorities[i] for i in idx], type=pa.string()),
        "order_count": pa.array([counts[i] for i in idx], type=pa.int64()),
    })


def try_tpch_q05(root, region_name, start_day, end_day):
    ctx = get_context()
    return _call_batch(
        ctx, "metal_arrow_tpch_q05",
        [c.c_char_p, c.c_char_p, c.c_int32, c.c_int32],
        [str(Path(root)).encode(), region_name.encode(), start_day, end_day],
    )


def try_tpch_q06(root, start_day, end_day, min_disc, max_disc, max_qty):
    ctx = get_context()
    if not ctx.metal:
        return None
    fn = getattr(_plugin(ctx.lib), "metal_arrow_tpch_q06", None)
    if fn is None:
        return None
    fn.argtypes = [c.c_void_p, c.c_char_p, *([c.c_int32] * 5), c.POINTER(c.c_int64), c.POINTER(c.c_uint32)]
    fn.restype = c.c_int
    total, count = c.c_int64(), c.c_uint32()
    with ctx.borrow() as handle:
        status = fn(handle, str(Path(root)).encode(), start_day, end_day, min_disc, max_disc, max_qty,
                    c.byref(total), c.byref(count))
        if status == f.ENOTSUP:
            return None
        ctx.check(status)
    return pa.table({"revenue": pa.array([total.value if count.value else None], type=pa.int64())})


def try_tpch_q07(root, nation1, nation2, start_day, mid_day, end_day, year0, year1):
    ctx = get_context()
    return _call_batch(
        ctx, "metal_arrow_tpch_q07",
        [c.c_char_p, c.c_char_p, c.c_char_p, *([c.c_int32] * 5)],
        [str(Path(root)).encode(), nation1.encode(), nation2.encode(),
         start_day, mid_day, end_day, year0, year1],
    )


def try_tpch_q08(root, region_name, target_nation, part_type, start_day, mid_day, end_day, year0, year1):
    ctx = get_context()
    return _call_batch(
        ctx, "metal_arrow_tpch_q08",
        [c.c_char_p, c.c_char_p, c.c_char_p, c.c_char_p, *([c.c_int32] * 5)],
        [str(Path(root)).encode(), region_name.encode(), target_nation.encode(), part_type.encode(),
         start_day, mid_day, end_day, year0, year1],
    )


def try_tpch_q09(root, color_substr):
    ctx = get_context()
    return _call_batch(
        ctx, "metal_arrow_tpch_q09",
        [c.c_char_p, c.c_char_p],
        [str(Path(root)).encode(), color_substr.encode()],
    )


def try_tpch_q10(root, start_day, end_day):
    ctx = get_context()
    return _call_batch(
        ctx, "metal_arrow_tpch_q10",
        [c.c_char_p, c.c_int32, c.c_int32],
        [str(Path(root)).encode(), start_day, end_day],
    )


def try_tpch_q11(root, nation_name, threshold_div):
    ctx = get_context()
    return _call_batch(
        ctx, "metal_arrow_tpch_q11",
        [c.c_char_p, c.c_char_p, c.c_int64],
        [str(Path(root)).encode(), nation_name.encode(), threshold_div],
    )


def try_tpch_q12(root, mode0, mode1, start_day, end_day):
    ctx = get_context()
    if not ctx.metal:
        return None
    fn = getattr(_plugin(ctx.lib), "metal_arrow_tpch_q12", None)
    if fn is None:
        return None
    fn.argtypes = [c.c_void_p, c.c_char_p, c.c_char_p, c.c_char_p, c.c_int32, c.c_int32, c.POINTER(c.c_int64)]
    fn.restype = c.c_int
    counts = (c.c_int64 * 4)()
    with ctx.borrow() as handle:
        status = fn(handle, str(Path(root)).encode(), mode0.encode(), mode1.encode(),
                    start_day, end_day, counts)
        if status == f.ENOTSUP:
            return None
        ctx.check(status)
    rows = [(m, counts[i * 2], counts[i * 2 + 1]) for i, m in enumerate((mode0, mode1))
            if counts[i * 2] or counts[i * 2 + 1]]
    rows.sort(key=lambda r: r[0])
    return pa.table({
        "l_shipmode": pa.array([r[0] for r in rows], type=pa.string()),
        "high_line_count": pa.array([r[1] for r in rows], type=pa.int64()),
        "low_line_count": pa.array([r[2] for r in rows], type=pa.int64()),
    })


def try_tpch_q13(root, word1, word2):
    ctx = get_context()
    return _call_batch(
        ctx, "metal_arrow_tpch_q13",
        [c.c_char_p, c.c_char_p, c.c_char_p],
        [str(Path(root)).encode(), word1.encode(), word2.encode()],
    )


def try_tpch_q14(root, promo_prefix, start_day, end_day):
    ctx = get_context()
    if not ctx.metal:
        return None
    fn = getattr(_plugin(ctx.lib), "metal_arrow_tpch_q14", None)
    if fn is None:
        return None
    fn.argtypes = [c.c_void_p, c.c_char_p, c.c_char_p, c.c_int32, c.c_int32,
                   c.POINTER(c.c_int64), c.POINTER(c.c_int64)]
    fn.restype = c.c_int
    promo, total = c.c_int64(), c.c_int64()
    with ctx.borrow() as handle:
        status = fn(handle, str(Path(root)).encode(), promo_prefix.encode(), start_day, end_day,
                    c.byref(promo), c.byref(total))
        if status == f.ENOTSUP:
            return None
        ctx.check(status)
    ratio = (promo.value / 100) / (total.value / 10000) if total.value else None
    return pa.table({"promo_revenue": pa.array([ratio], type=pa.float64())})


def try_tpch_q15(root, start_day, end_day):
    ctx = get_context()
    return _call_batch(
        ctx, "metal_arrow_tpch_q15",
        [c.c_char_p, c.c_int32, c.c_int32],
        [str(Path(root)).encode(), start_day, end_day],
    )


def try_tpch_q16(root, excl_brand, excl_type_prefix, sizes, excl_w1, excl_w2):
    ctx = get_context()
    arr = (c.c_int32 * len(sizes))(*sizes)
    return _call_batch(
        ctx, "metal_arrow_tpch_q16",
        [c.c_char_p, c.c_char_p, c.c_char_p, c.POINTER(c.c_int32), c.c_uint32, c.c_char_p, c.c_char_p],
        [str(Path(root)).encode(), excl_brand.encode(), excl_type_prefix.encode(),
         arr, len(sizes), excl_w1.encode(), excl_w2.encode()],
    )


def try_tpch_q17(root, brand, container):
    ctx = get_context()
    if not ctx.metal:
        return None
    fn = getattr(_plugin(ctx.lib), "metal_arrow_tpch_q17", None)
    if fn is None:
        return None
    fn.argtypes = [c.c_void_p, c.c_char_p, c.c_char_p, c.c_char_p, c.POINTER(c.c_int64), c.POINTER(c.c_uint32)]
    fn.restype = c.c_int
    cents, count = c.c_int64(), c.c_uint32()
    with ctx.borrow() as handle:
        status = fn(handle, str(Path(root)).encode(), brand.encode(), container.encode(),
                    c.byref(cents), c.byref(count))
        if status == f.ENOTSUP:
            return None
        ctx.check(status)
    return pa.table({"avg_yearly": pa.array([cents.value / 700 if count.value else None], type=pa.float64())})


def try_tpch_q18(root, qty_threshold):
    ctx = get_context()
    return _call_batch(
        ctx, "metal_arrow_tpch_q18",
        [c.c_char_p, c.c_int32],
        [str(Path(root)).encode(), qty_threshold],
    )


def try_tpch_q19(root, b0, b1, b2, qty_bounds6):
    ctx = get_context()
    if not ctx.metal or len(qty_bounds6) != 6:
        return None
    fn = getattr(_plugin(ctx.lib), "metal_arrow_tpch_q19", None)
    if fn is None:
        return None
    fn.argtypes = [c.c_void_p, c.c_char_p, c.c_char_p, c.c_char_p, c.c_char_p,
                   c.POINTER(c.c_int32), c.POINTER(c.c_int64), c.POINTER(c.c_uint32)]
    fn.restype = c.c_int
    qb = (c.c_int32 * 6)(*qty_bounds6)
    rev, cnt = c.c_int64(), c.c_uint32()
    with ctx.borrow() as handle:
        status = fn(handle, str(Path(root)).encode(), b0.encode(), b1.encode(), b2.encode(),
                    qb, c.byref(rev), c.byref(cnt))
        if status == f.ENOTSUP:
            return None
        ctx.check(status)
    return pa.table({"revenue": pa.array([rev.value if cnt.value else None], type=pa.int64())})


def try_tpch_q20(root, name_prefix, start_day, end_day, nation_name):
    ctx = get_context()
    return _call_batch(
        ctx, "metal_arrow_tpch_q20",
        [c.c_char_p, c.c_char_p, c.c_int32, c.c_int32, c.c_char_p],
        [str(Path(root)).encode(), name_prefix.encode(), start_day, end_day, nation_name.encode()],
    )


def try_tpch_q21(root, nation_name):
    ctx = get_context()
    return _call_batch(
        ctx, "metal_arrow_tpch_q21",
        [c.c_char_p, c.c_char_p],
        [str(Path(root)).encode(), nation_name.encode()],
    )


def try_tpch_q22(root, codes7):
    ctx = get_context()
    if len(codes7) != 7:
        return None
    enc = [s.encode() for s in codes7]
    arr = (c.c_char_p * 7)(*enc)
    return _call_batch(
        ctx, "metal_arrow_tpch_q22",
        [c.c_char_p, c.POINTER(c.c_char_p)],
        [str(Path(root)).encode(), arr],
    )
