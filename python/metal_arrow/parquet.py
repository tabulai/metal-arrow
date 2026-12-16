"""Projected single-file Parquet reads with optional fixed-width transforms."""

import ctypes as c
from dataclasses import dataclass
from functools import cached_property, lru_cache
import os
from pathlib import Path
import re

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import _ffi as f
from ._context import NativeError, get_context
from ._table import Table, table


@dataclass(frozen=True)
class Transform:
    """One exact column conversion, callable on an Arrow column as well."""

    op: str
    args: tuple[str, ...] = ()
    scale: int = 0

    def __post_init__(self):
        if self.op in ("unscaled", "whole", "date_days", "year"):
            if self.args or type(self.scale) is not int or not 0 <= self.scale <= 18:
                raise ValueError("expected an integer decimal scale from 0 through 18")
        elif self.op == "contains_in_order":
            if len(self.args) != 2:
                raise ValueError("expected two ordered substrings")
        elif self.op == "prefix_index_in":
            if type(self.scale) is not int or not 1 <= self.scale < 2**31:
                raise ValueError("prefix must be a positive number of code points")
        elif self.op not in ("is_in", "index_in"):
            if self.op not in ("equal", "starts_with", "ends_with", "contains") or len(self.args) != 1:
                raise ValueError("unsupported Parquet transform or argument count")
        if not all(isinstance(s, str) for s in self.args):
            raise TypeError("string predicates require UTF-8 strings")

    @cached_property
    def _options(self):
        return pa.array(self.args, type=pa.string())

    def __call__(self, values):
        if self.op in ("unscaled", "whole"):
            dtype = values.type
            if not pa.types.is_decimal(dtype) or dtype.scale != self.scale or dtype.precision > 18:
                raise ValueError(f"expected a decimal with scale {self.scale} and precision at most 18")
            if self.op == "whole":
                return pc.cast(values, pa.int64(), safe=True)
            # Decimal64 and int64 have identical storage, including negative
            # values. Narrow with a checked cast before reinterpreting.
            narrowed = pc.cast(values, pa.decimal64(18, self.scale))
            if isinstance(narrowed, pa.Array):
                return narrowed.view(pa.int64())
            return pa.chunked_array([chunk.view(pa.int64()) for chunk in narrowed.chunks], type=pa.int64())
        if self.op in ("date_days", "year"):
            if not pa.types.is_date32(values.type):
                raise ValueError(f"{self.op} requires date32")
            return _years(values) if self.op == "year" else pc.cast(values, pa.int32())
        if not (pa.types.is_string(values.type) or pa.types.is_large_string(values.type)):
            raise ValueError("string predicates require UTF-8 columns")
        if self.op in ("index_in", "is_in", "prefix_index_in"):
            options = self._options if pa.types.is_string(values.type) else self._options.cast(values.type)
            if self.op == "prefix_index_in":
                return pc.index_in(pc.utf8_slice_codeunits(values, 0, self.scale), value_set=options)
            return getattr(pc, self.op)(values, value_set=options)
        if self.op == "contains_in_order":
            pattern = "(?s)" + ".*".join(map(re.escape, self.args))
            return pc.match_substring_regex(values, pattern)
        fn = pc.match_substring if self.op == "contains" else getattr(pc, self.op)
        return fn(values, self.args[0])


def _years(values):
    # Match the native reader exactly over all of date32. PyArrow's year
    # kernel overflows for day counts near the int32 limits.
    if isinstance(values, pa.ChunkedArray):
        return pa.chunked_array([_years(chunk) for chunk in values.chunks], type=pa.int32())
    z = pc.cast(values, pa.int32()).fill_null(0).to_numpy().astype(np.int64) + 719468
    era = z // 146097
    doe = z - era * 146097
    yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365
    doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    years = (yoe + era * 400 + ((5 * doy + 2) // 153 >= 10)).astype(np.int32)
    mask = values.is_null().to_numpy(zero_copy_only=False) if values.null_count else None
    return pa.array(years, type=pa.int32(), mask=mask)


def unscaled(scale):
    """Return the exact signed int64 coefficient of a decimal of the given scale."""
    return Transform("unscaled", scale=scale)


def whole(scale):
    """Return integer units, rejecting fractional values instead of rounding."""
    return Transform("whole", scale=scale)


def date_days():
    """Return signed int32 days since the Unix epoch."""
    return Transform("date_days")


def year():
    """Return the int32 proleptic Gregorian year of a date32 column."""
    return Transform("year")


def equal(value):
    return Transform("equal", (value,))


def starts_with(prefix):
    return Transform("starts_with", (prefix,))


def ends_with(suffix):
    return Transform("ends_with", (suffix,))


def contains(text):
    """Test for a literal, case-sensitive UTF-8 substring."""
    return Transform("contains", (text,))


def contains_in_order(first, second):
    """Test for two non-overlapping literal substrings in this order."""
    return Transform("contains_in_order", (first, second))


def is_in(values):
    """Test membership in a sequence of strings. Null input gives false."""
    return Transform("is_in", tuple(values))


def index_in(values, *, prefix=None):
    """Map strings to their first int32 index, with nulls for missing values.

    With prefix=n, look up only the first n code points of each string, as
    in SQL's substring(text, 1, n). Shorter strings are compared whole.
    """
    if prefix is None:
        return Transform("index_in", tuple(values))
    return Transform("prefix_index_in", tuple(values), scale=prefix)


# Private interface to the optional reader. Lengths preserve embedded NULs.
class _Text(c.Structure):
    _fields_ = [("data", c.c_char_p), ("size", c.c_size_t)]


class _Request(c.Structure):
    _fields_ = [("name", c.c_char_p), ("op", c.c_char_p), ("scale", c.c_int32),
                ("count", c.c_int32), ("args", c.POINTER(_Text))]


@lru_cache(maxsize=8)
def _plugin(core):
    if not isinstance(core, c.CDLL):
        return None
    path = Path(core._name).resolve()
    library = path.with_name(f"libmetalarrow_parquet_{pa.cpp_build_info.so_version}{path.suffix}")
    if not library.is_file():
        return None
    try:
        plugin = c.CDLL(str(library))
    except OSError:
        # An optional local build can outlive its PyArrow installation.
        return None
    if c.cast(plugin.ma_context_retain, c.c_void_p).value != c.cast(core.ma_context_retain, c.c_void_p).value:
        raise RuntimeError("Parquet reader and context use different Metal Arrow libraries")
    scan = plugin.metal_arrow_read_parquet
    scan.argtypes = [c.c_void_p, c.c_char_p, c.POINTER(_Request), c.c_int32, c.POINTER(c.c_void_p)]
    scan.restype = c.c_int
    return plugin


def _reader(core):
    plugin = _plugin(core)
    return plugin.metal_arrow_read_parquet if plugin is not None else None


def native_available(context=None):
    """Whether this local build includes the matching native Parquet reader."""
    return _reader((context or get_context()).lib) is not None


def _request(name, transform):
    if transform is None:
        return _Request(name.encode(), b"", 0, 0, None)
    values = [v.encode() for v in transform.args]
    args = (_Text * len(values))(*(_Text(v, len(v)) for v in values))
    return _Request(name.encode(), transform.op.encode(), transform.scale, len(values), args)


def read_parquet(path, columns=None, *, transforms=None, engine="auto", context=None):
    """Read selected columns of a local Parquet file into a resident Table.

    Map source names to transforms from metal_arrow.parquet. Unspecified
    columns retain their logical types. The native reader supports flat,
    non-null signed int32/int64 and date32 columns, physical INT64 decimals
    with an explicit transformation, and transformed UTF-8 columns. Other
    projections use PyArrow. Pass engine="native" to disallow fallback or
    engine="pyarrow" to force it.
    """
    if engine not in ("auto", "native", "pyarrow"):
        raise ValueError("engine must be 'auto', 'native' or 'pyarrow'")
    if isinstance(columns, str):
        raise TypeError("columns must be a sequence of names")
    path = os.fsencode(path)
    if b"\0" in path:
        raise ValueError("invalid Parquet path")
    names = pq.read_schema(os.fsdecode(path)).names if columns is None else list(columns)
    transforms = dict(transforms or {})
    if not names or any(not isinstance(n, str) or "\0" in n for n in names) or len(set(names)) != len(names):
        raise ValueError("expected unique Parquet column names")
    if not transforms.keys() <= set(names):
        raise ValueError("transforms must refer to projected columns")
    if not all(isinstance(t, Transform) for t in transforms.values()):
        raise TypeError("expected metal_arrow.parquet transforms")
    ctx = context or get_context()
    # Large membership sets benefit from Arrow's hash table. The native
    # comparisons target small sets evaluated against a local dictionary.
    small_sets = all(len(t.args) <= 64 for t in transforms.values())
    scan = None if engine == "pyarrow" or not small_sets else _reader(ctx.lib)
    if scan is not None:
        requests = (_Request * len(names))(*(_request(n, transforms.get(n)) for n in names))
        out = c.c_void_p()
        with ctx.borrow() as handle:
            status = scan(handle, path, requests, len(names), c.byref(out))
            if status == f.OK:
                return Table._from_handle(ctx, out.value)
            if status != f.ENOTSUP:
                try:
                    ctx.check(status)
                except NativeError as exc:
                    if status == f.EINVAL:
                        raise ValueError(str(exc)) from exc
                    raise
    if engine == "native":
        raise NotImplementedError("native Parquet reader unavailable or projection unsupported")
    with pq.ParquetFile(os.fsdecode(path)) as source:
        if any(source.schema_arrow.get_field_index(n) < 0 for n in names):
            raise ValueError("missing or ambiguous Parquet column")
        data = source.read(columns=names).select(names)
    for name, transform in transforms.items():
        data = data.set_column(data.schema.get_field_index(name), name, transform(data[name]))
    return table(data, context=ctx)
