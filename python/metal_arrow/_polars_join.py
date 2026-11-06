"""Explicit Polars dimension joins over ordinary eager frames."""

import ctypes as c
from contextlib import ExitStack
from functools import lru_cache
from inspect import signature

import polars as pl
import pyarrow as pa

from . import _ffi as f
from ._context import NativeError, execution_route, get_context
from .relational import _acquire, _native


_JOIN_PARAMETERS = signature(pl.DataFrame.join).parameters
_NULL_KEYWORD = "nulls_equal" if "nulls_equal" in _JOIN_PARAMETERS else "join_nulls"
_LEFT_ORDER = {"maintain_order": "left"} if "maintain_order" in _JOIN_PARAMETERS else {}
_DUPLICATE_KEY = "left lookup requires unique build keys"


@lru_cache(maxsize=4)
def _validate_unmatched_nulls(empty_left, null_keys):
    # Some Polars releases reject even one unmatched null under m:1. Ask the
    # installed validator on a one- or two-row witness, and cache accepted cases.
    build = pl.Series("key", [None] * null_keys, dtype=pl.Int64).to_frame()
    probe = build.head(0 if empty_left else 1)
    probe.join(build, on="key", how="left", validate="m:1", **{_NULL_KEYWORD: False})


def _lookup(probe, build, payload, nulls_equal, execution):
    """Return one gathered Int64 payload or a nullable right-row index per left row."""
    context = get_context()
    route = execution_route(context, execution)
    if route == f.GPU and not context.metal:
        raise NativeError(f.ENOTSUP, "a GPU join requires a Metal context")
    operation = ("ma_chunked_left_lookup_i64_with_options" if payload is None
                 else "ma_chunked_left_gather_i64_with_options")
    native = _native(context, operation)
    options = f.LeftJoinOptions(c.sizeof(f.LeftJoinOptions), f.ARROW_ABI_VERSION, nulls_equal, 0)
    with context.lock, ExitStack() as resources:
        columns = (probe, build) if payload is None else (probe, build, payload)
        inputs = [_acquire(context, resources, pa.chunked_array(col)) for col in columns]
        result = c.c_void_p()
        context.check(native(context.handle, *inputs, c.byref(options), route, c.byref(result)))
        resources.callback(context.release, "column", result.value)
        return pl.from_arrow(context.export_column(result.value), rechunk=False)


def join(left, right, on, *, how="left", validate="m:m", nulls_equal=False, suffix="_right", execution=None):
    """Left join two eager DataFrames on one equally named Int64 key, in left order.

    The native path checks uniqueness of matching right keys on every call. Null
    keys do not match unless ``nulls_equal=True``. One Int64 payload is gathered
    natively. For other payloads, Polars gathers using the native row positions.
    Left columns pass through, and overlapping right names receive ``suffix``.

    With ``validate="m:1"``, validation follows the installed Polars version.
    With ``validate="m:m"``, repeated matching build keys use stock Polars
    for ``execution=None`` or ``"auto"``. Forced ``"gpu"`` or ``"cpu"`` raises
    NativeError for that unsupported expansion. None selects Metal when available
    and CPU otherwise. As in the other explicit functions, "auto" uses the
    native runtime's default route.
    """
    if not isinstance(left, pl.DataFrame) or not isinstance(right, pl.DataFrame):
        raise TypeError("left and right must be eager Polars DataFrames")
    if not isinstance(on, str):
        raise TypeError("on must be a single shared column name")
    if how != "left":
        raise ValueError("this join supports how='left'")
    if validate not in ("m:m", "m:1"):
        raise ValueError("validate must be 'm:m' or 'm:1'")
    if execution not in (None, "auto", "cpu", "gpu"):
        raise ValueError("execution must be None, 'cpu', 'gpu' or 'auto'")
    if not isinstance(nulls_equal, bool) or not isinstance(suffix, str):
        raise TypeError("nulls_equal must be Boolean and suffix must be a string")
    probe, build = left.get_column(on), right.get_column(on)
    if probe.dtype != pl.Int64 or build.dtype != pl.Int64:
        raise TypeError("both join keys must have Polars Int64 dtype")

    stock_options = {"on": on, "how": "left", "validate": validate, "suffix": suffix,
                     _NULL_KEYWORD: nulls_equal, **_LEFT_ORDER}
    payloads = [column for column in right.get_columns() if column.name != on]
    left_names = set(left.columns)
    names = [col.name + suffix if col.name in left_names else col.name for col in payloads]
    if len(left_names.union(names)) != len(left_names) + len(names):
        # Let stock report the exact schema error and its precedence over validation.
        return left.join(right, **stock_options)

    if validate == "m:1" and not nulls_equal:
        nulls = build.null_count()
        if nulls:
            _validate_unmatched_nulls(left.height == 0, min(nulls, 2))

    direct = len(payloads) == 1 and payloads[0].dtype == pl.Int64
    try:
        found = _lookup(probe, build, payloads[0] if direct else None, nulls_equal, execution)
    except NativeError as error:
        if error.status != f.ENOTSUP or not str(error).endswith(": " + _DUPLICATE_KEY):
            raise
        if validate == "m:1":
            # Return Polars' own validation error on the actual duplicate build
            # keys. One probe row (or none) suffices for many-to-one validation.
            probe.head(1).to_frame().join(build.to_frame(), **stock_options)
        if execution in ("cpu", "gpu"):
            raise
        return left.join(right, **stock_options)

    if direct:
        return left.hstack([found.rename(names[0])])
    return left.hstack([col.gather(found).rename(name) for col, name in zip(payloads, names)])
