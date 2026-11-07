"""Squared Pearson correlation for observed groups of pairwise-complete values."""
import ctypes as c
from contextlib import ExitStack

import numpy as np
import pyarrow as pa

from . import _ffi as f, primitives
from ._aggregate import (_finish, _group_keys, _group_snapshots, _group_source, _numpy_data,
                         _observed_groups, _one, _result_keys)
from ._context import execution_route, get_context
from ._segment_native import _view, measure_view


def _scores(call, out, restore):
    values = call.read(out.values, np.float64)[restore]
    valid = call.read_validity(out.validity, out.length)
    return pa.array(values, mask=None if valid is None else ~valid[restore])


def _dense_correlation(context, keys, physical, x, y, buffers):
    native = getattr(context.lib, "ma_group_corr_squared_i32", None)
    if native is None or any(not buffers.get(name) for name in (*keys, x, y)):
        return None
    if physical[0].type not in (pa.int8(), pa.int16(), pa.int32()) or physical[1].type != pa.int32():
        return None
    rows = len(physical[0])
    if not rows:
        return None
    # The signed keys may be negative. Unsigned views put those keys above
    # the dense limit, and the native kernel validates the entire snapshots.
    codes = [_numpy_data(k).view(f"u{k.type.bit_width // 8}") for k in physical]
    cards = [int(v[:1024].max()) + 1 for v in codes]
    limit = min(1 << 20, max(256, rows))
    if cards[0] * cards[1] > limit:
        return None
    views = [_view(buffers[name], rows, width) for name, width in
             zip((*keys, x, y), (codes[0].itemsize, 4, 4, 4))]
    first, out = c.c_void_p(), f.FixedWidthResult()
    with primitives._Call(context, "gpu") as call:
        def reduce(bounds):
            return native(call.handle, *(c.byref(view) for view in views), *bounds, f.GPU,
                          c.byref(first), c.byref(out))

        status = reduce(cards)
        if status == f.EINVAL:
            exact = [int(v.max()) + 1 for v in codes]
            if exact[0] * exact[1] > limit:
                return None
            if cards != exact:
                status = reduce(exact)
        if status == f.ENOTSUP:
            return None
        call.check(status)
        call.keep(first.value, out.values, out.validity)
        representatives = call.read(first.value, np.uint32)
        restore = np.argsort(representatives, kind="stable")
        return representatives[restore], _scores(call, out, restore)


def _center(values, starts, counts):
    # Scaling each group's coordinates by a power of two leaves its
    # correlation invariant. It makes subtraction safe at either binary64
    # exponent limit. Subtract an observation before computing the mean so
    # small differences around a large common offset survive rounding.
    magnitude = np.maximum.reduceat(np.abs(values), starts)
    exponent = np.frexp(magnitude)[1]
    shifted = np.ldexp(values, np.repeat(-exponent, counts))
    shifted -= np.repeat(shifted[starts], counts)
    means = np.add.reduceat(shifted, starts) / counts
    shifted -= np.repeat(means, counts)
    return shifted


def _integer_coordinates(values):
    # Every finite binary64 number is a dyadic rational. One common binary
    # exponent per axis turns this group's data into exact integers.
    shift = min(1074, max(0, 53 - int(np.frexp(values)[1].min())))
    for value in values:
        numerator, denominator = float(value).as_integer_ratio()
        yield numerator << (shift - (denominator.bit_length() - 1))


def _exact_score(a, b):
    n = len(a)
    sx = sy = xx = yy = xy = 0
    for x, y in zip(_integer_coordinates(a), _integer_coordinates(b)):
        sx += x
        sy += y
        xx += x * x
        yy += y * y
        xy += x * y
    covariance = n * xy - sx * sy
    return covariance**2 / ((n * xx - sx * sx) * (n * yy - sy * sy))


def _block_correlation(a, b, paired, starts, sizes):
    # Keep groups with zero pairs in the output. An infinite observation in
    # a complete pair gives a valid NaN once there are two complete pairs.
    counts = np.add.reduceat(paired, starts, dtype=np.int64)
    infinite = np.logical_or.reduceat(paired & (np.isinf(a) | np.isinf(b)), starts)
    missing = counts < 2
    values = np.full(len(starts), np.nan)
    active = ~missing & ~infinite
    if np.any(active):
        take = paired & np.repeat(active, sizes)
        n = counts[active]
        begin = np.cumsum(n) - n
        finite_a, finite_b = a[take], b[take]
        with np.errstate(under="ignore"):
            dx = _center(finite_a, begin, n)
            dy = _center(finite_b, begin, n)
            xx = np.add.reduceat(dx * dx, begin)
            yy = np.add.reduceat(dy * dy, begin)
            xy = np.add.reduceat(dx * dy, begin)
            defined = (xx > 0) & (yy > 0)
            squared = np.zeros_like(xy)
            np.divide(xy * xy, xx * yy, out=squared, where=defined)
        # Nearly orthogonal coordinates can cancel down to roundoff, even
        # after centering. Recompute such groups from the original values.
        for g in np.flatnonzero(defined & (squared <= np.finfo(np.float64).eps)):
            section = slice(begin[g], begin[g] + n[g])
            squared[g] = _exact_score(finite_a[section], finite_b[section])
        values[active] = np.minimum(squared, 1.)
        missing[active] = ~defined
    return values, missing


def _segmented_correlation(context, execution, physical, left, right, x_buffer, y_buffer):
    first, order, offsets, restore = _observed_groups(physical, context, execution)
    if order is None:
        return first, pa.nulls(len(physical[0]) if first is None else len(first), type=pa.float64())
    native = getattr(context.lib, "ma_cpu_segment_corr_squared_i32", None)
    if native is not None and left.type == right.type == pa.int32():
        with primitives._Call(context, "cpu") as call:
            bounds, positions = call.view(offsets), call.view(order)
            a = measure_view(call, left, x_buffer)
            b = measure_view(call, right, y_buffer)
            out = f.FixedWidthResult()
            call.check(native(call.handle, c.byref(bounds), c.byref(positions), c.byref(a), c.byref(b),
                              f.CPU, c.byref(out)))
            call.keep(out.values, out.validity)
            return first, _scores(call, out, restore)
    a, b = _numpy_data(left), _numpy_data(right)
    masks = [col.is_valid().to_numpy(zero_copy_only=False) for col in (left, right) if col.null_count]
    groups = len(restore)
    values, missing = np.empty(groups), np.empty(groups, dtype=bool)
    # Limit row-sized temporaries to a batch of complete groups.
    i = 0
    while i < groups:
        stop = max(i + 1, int(offsets.searchsorted(int(offsets[i]) + 524288, side="right")) - 1)
        rows = order[offsets[i]:offsets[stop]]
        av, bv = a[rows].astype(np.float64, copy=False), b[rows].astype(np.float64, copy=False)
        paired = ~(np.isnan(av) | np.isnan(bv))
        for mask in masks:
            paired &= mask[rows]
        boundaries = offsets[i:stop + 1].astype(np.intp) - int(offsets[i])
        values[i:stop], missing[i:stop] = _block_correlation(av, bv, paired, boundaries[:-1], np.diff(boundaries))
        i = stop
    return first, pa.array(values[restore], mask=missing[restore])


def group_corr_squared(table, by, x, y, *, result_name="r2", execution=None, output="arrow"):
    """Return squared Pearson correlation by key, in first-appearance order.

    Supply one or more int32 or string keys (including string categoricals)
    and two int32 or float64 measures. Rows with a missing key are dropped.
    Each group uses only pairs for which both measures are present and
    non-NaN. Fewer than two pairs or a constant finite coordinate yields
    null. With at least two pairs, any infinity in a complete pair yields
    a valid NaN. Choose output="pandas" for a DataFrame.
    """
    if output not in ("arrow", "pandas"):
        raise ValueError("output must be 'arrow' or 'pandas'")
    keys = _group_keys(by)
    if not all(isinstance(name, str) for name in (x, y, result_name)) or result_name in keys:
        raise ValueError("expected string measure and result names, with a result name distinct from the keys")
    measures = list(dict.fromkeys((x, y)))
    source, selected = _group_source(table, keys, measures)
    context = get_context()
    route = execution_route(context, execution)
    integers = all(selected[name].type == pa.int32() for name in measures)
    dense = route == f.GPU and context.metal and len(keys) == 2 and integers
    with context.lock, ExitStack() as lifetime:
        retain = ()
        if integers:
            retain = selected if dense else measures
        key_data, snapshots, buffers = _group_snapshots(context, selected, keys, measures, retain, lifetime)
        physical = [array for array, _ in key_data]
        result = _dense_correlation(context, keys, physical, x, y, buffers) if dense else None
        if result is None:
            result = _segmented_correlation(context, execution, physical, _one(snapshots[x]), _one(snapshots[y]),
                                            buffers.get(x), buffers.get(y))
        first, correlations = result
        arrays, fields = _result_keys(source, keys, key_data, first)
        return _finish(source, [*fields, pa.field(result_name, pa.float64())], [*arrays, correlations], output)
