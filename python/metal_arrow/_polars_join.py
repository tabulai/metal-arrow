"""Explicit Polars dimension and membership joins over ordinary eager frames."""

import ctypes as c
from contextlib import ExitStack
from functools import lru_cache
from inspect import signature

import polars as pl
import pyarrow as pa

from . import _ffi as f, _residency
from ._context import NativeError, execution_route, get_context
from .relational import _acquire, _native


_JOIN_PARAMETERS = signature(pl.DataFrame.join).parameters
_NULL_KEYWORD = "nulls_equal" if "nulls_equal" in _JOIN_PARAMETERS else "join_nulls"
_LEFT_ORDER = {"maintain_order": "left"} if "maintain_order" in _JOIN_PARAMETERS else {}
_DUPLICATE_KEY = "left lookup requires unique build keys"

# Bind our own function object without changing ctypes.pythonapi's shared
# prototype. The capsule owns the stream; the native importer only borrows it.
_capsule_pointer = c.PYFUNCTYPE(c.c_void_p, c.py_object, c.c_char_p)(
    ("PyCapsule_GetPointer", c.pythonapi))
_STREAM_CAPSULE = b"arrow_array_stream"


@lru_cache(maxsize=4)
def _validate_unmatched_nulls(empty_left, null_keys):
    # Some Polars releases reject even one unmatched null under m:1. Ask the
    # installed validator on a one- or two-row witness, and cache accepted cases.
    build = pl.Series("key", [None] * null_keys, dtype=pl.Int64).to_frame()
    probe = build.head(0 if empty_left else 1)
    probe.join(build, on="key", how="left", validate="m:1", **{_NULL_KEYWORD: False})


def _validate_membership(how):
    # Polars rejects m:1 for semi/anti, even on empty unique inputs. Use its
    # actual join kind so the installed version supplies the precise error.
    empty = pl.Series("key", [], dtype=pl.Int64).to_frame()
    empty.join(empty, on="key", how=how, validate="m:1")


def _stock_join(left, right, options):
    if options["how"] != "inner" or _LEFT_ORDER:
        return left.join(right, **options)
    # Older Polars has no maintain_order for joins. Keep the public left-order
    # contract when duplicate build keys require its expanding inner join.
    occupied = set(left.columns) | set(right.columns)
    occupied.update(name + options["suffix"] for name in right.columns)
    ordinal = "__metal_arrow_left_order"
    while ordinal in occupied:
        ordinal += "_"
    joined = left.with_row_index(ordinal).join(right, **options)
    return joined.sort(ordinal, maintain_order=True).drop(ordinal)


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


def _acquire_key_stream(context, resources, column):
    """Snapshot a Polars key stream without Python wrappers for every chunk."""
    native = getattr(context.lib, "ma_chunked_import_stream_with_copy_count", None)
    export = getattr(column, "__arrow_c_stream__", None)
    if native is None or export is None:
        return _acquire(context, resources, pa.chunked_array(column))

    result, copied = c.c_void_p(), c.c_uint64()
    # Own the output slot before calling, including a result published just
    # before KeyboardInterrupt is delivered at the ctypes return boundary.
    resources.callback(lambda: context.release("chunked", result.value))
    capsule = export(None)  # Polars 1.3 requires the explicit requested schema.
    try:
        stream = c.cast(_capsule_pointer(capsule, _STREAM_CAPSULE), c.POINTER(f.ArrowArrayStream))
        context.check(native(context.handle, stream, None, c.byref(result), c.byref(copied)))
    finally:
        # Release the caller-owned stream even if a retained exception keeps
        # this frame alive. The result independently owns its snapshots.
        del capsule
    _residency.record_import(copied.value)
    return result.value


def _membership(probe, build, nulls_equal, execution):
    """Return a non-null Boolean membership mask for every probe row."""
    context = get_context()
    native = _native(context, "ma_chunked_membership_i64_with_options")
    route = execution_route(context, execution)
    if route == f.GPU and not context.metal:
        raise NativeError(f.ENOTSUP, "a GPU join requires a Metal context")
    options = f.LeftJoinOptions(c.sizeof(f.LeftJoinOptions), f.ARROW_ABI_VERSION, nulls_equal, 0)
    with context.lock, ExitStack() as resources:
        inputs = [_acquire_key_stream(context, resources, column) for column in (probe, build)]
        result = c.c_void_p()
        # Capture the out-slot before calling: cleanup also owns a result
        # published just before an interruption at the ctypes return boundary.
        resources.callback(lambda: context.release("column", result.value))
        context.check(native(context.handle, *inputs, c.byref(options), route, c.byref(result)))
        return pl.from_arrow(context.export_column(result.value), rechunk=False)


def join(left, right, on, *, how="left", validate="m:m", nulls_equal=False, suffix="_right", execution=None):
    """Join eager DataFrames on one equally named Int64 key.

    ``how`` accepts left, inner, semi or anti, preserving left order. Native
    semi/anti membership accepts duplicate right keys and returns each selected
    left row once. Left/inner check uniqueness of all matchable right keys,
    including unused keys, on every call. Null keys do not match unless
    ``nulls_equal=True``. A left join with one Int64
    payload gathers it natively. Inner joins and other payload layouts use
    Polars gathers from native row positions; a matched null payload is still
    a match. Overlapping right names receive ``suffix``. Semi/anti return only
    left columns and never import right payloads.

    With ``validate="m:1"``, validation follows the installed Polars version
    and join kind; tested versions reject this option for semi/anti joins.
    Inner validation with unmatched right nulls uses the actual stock key join
    because older versions' validation depends on the probe cardinality.
    With ``validate="m:m"``, duplicate matchable build keys for left/inner use
    stock Polars for ``execution=None`` or ``"auto"``. Forced ``"gpu"`` or
    ``"cpu"`` raises NativeError for that unsupported lookup. Semi/anti require
    a native library with Boolean membership; older libraries report unsupported
    rather than silently falling back to stock.
    An older Polars inner fallback sorts by a temporary left ordinal to preserve
    order. None selects Metal when available and CPU otherwise. As in the
    other explicit functions, "auto" uses the
    native runtime's default route.
    """
    if not isinstance(left, pl.DataFrame) or not isinstance(right, pl.DataFrame):
        raise TypeError("left and right must be eager Polars DataFrames")
    if not isinstance(on, str):
        raise TypeError("on must be a single shared column name")
    if how not in ("left", "inner", "semi", "anti"):
        raise ValueError("how must be 'left', 'inner', 'semi' or 'anti'")
    if validate not in ("m:m", "m:1"):
        raise ValueError("validate must be 'm:m' or 'm:1'")
    if execution not in (None, "auto", "cpu", "gpu"):
        raise ValueError("execution must be None, 'cpu', 'gpu' or 'auto'")
    if not isinstance(nulls_equal, bool) or not isinstance(suffix, str):
        raise TypeError("nulls_equal must be Boolean and suffix must be a string")
    probe, build = left.get_column(on), right.get_column(on)
    if probe.dtype != pl.Int64 or build.dtype != pl.Int64:
        raise TypeError("both join keys must have Polars Int64 dtype")

    stock_options = {"on": on, "how": how, "validate": validate, "suffix": suffix,
                     _NULL_KEYWORD: nulls_equal, **_LEFT_ORDER}
    membership = how in ("semi", "anti")
    if membership:
        if validate == "m:1":
            _validate_membership(how)
        matches = _membership(probe, build, nulls_equal, execution)
        return left.filter(matches.not_() if how == "anti" else matches)
    else:
        payloads = [column for column in right.get_columns() if column.name != on]
        left_names = set(left.columns)
        names = [col.name + suffix if col.name in left_names else col.name for col in payloads]
        if len(left_names.union(names)) != len(left_names) + len(names):
            # Let stock report the exact schema error and its precedence over validation.
            return left.join(right, **stock_options)

    if validate == "m:1" and not nulls_equal:
        nulls = build.null_count()
        if nulls:
            if how == "inner":
                probe.to_frame().join(build.to_frame(), **stock_options)
            else:
                _validate_unmatched_nulls(left.height == 0, min(nulls, 2))

    direct = how == "left" and len(payloads) == 1 and payloads[0].dtype == pl.Int64
    try:
        found = _lookup(probe, build, payloads[0] if direct else None, nulls_equal, execution)
    except NativeError as error:
        if error.status != f.ENOTSUP or not str(error).endswith(": " + _DUPLICATE_KEY):
            raise
        if validate == "m:1":
            # Return Polars' own validation error on the actual duplicate build
            # keys. Inner validation may depend on the actual probe cardinality.
            validation_probe = probe if how == "inner" else probe.head(1)
            validation_probe.to_frame().join(build.to_frame(), **stock_options)
        if execution in ("cpu", "gpu"):
            raise
        return _stock_join(left, right, stock_options)

    if direct:
        return left.hstack([found.rename(names[0])])
    if how == "inner":
        matches = found.is_not_null()
        left, found = left.filter(matches), found.filter(matches)
    return left.hstack([col.gather(found).rename(name) for col, name in zip(payloads, names)])
