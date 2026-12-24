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


# Keep the original fused-reader spellings on the same transform paths.
def date_year():
    """Alias for year()."""
    return year()


def prefix_index_in(length, values):
    """Look up the first length Unicode code points, including short strings."""
    return index_in(values, prefix=length)


# Private interface to the optional reader. Lengths preserve embedded NULs.
class _Text(c.Structure):
    _fields_ = [("data", c.c_char_p), ("size", c.c_size_t)]


class _Request(c.Structure):
    _fields_ = [("name", c.c_char_p), ("op", c.c_char_p), ("scale", c.c_int32),
                ("count", c.c_int32), ("args", c.POINTER(_Text))]


class _Term(c.Structure):
    _fields_ = [("field", c.c_int32), ("other", c.c_int32), ("op", c.c_int32), ("reserved", c.c_int32),
                ("scalar", c.c_int64), ("span", c.c_uint64), ("bits", c.c_void_p)]


# Term codes shared with src/parquet/scan.cpp. Comparisons match MA_COMPARE_*.
_COMPARE = {"==": 0, "!=": 1, "<": 2, "<=": 3, ">": 4, ">=": 5}
_FLIPPED = {"==": "==", "!=": "!=", "<": ">", "<=": ">=", ">": "<", ">=": "<="}
_TERM_TRUE, _TERM_FALSE, _TERM_VALID, _TERM_IN_SET = 6, 7, 8, 9
_BOOLEAN_OPS = frozenset({"equal", "is_in", "starts_with", "ends_with", "contains", "contains_in_order"})
_CODE_OPS = frozenset({"index_in", "prefix_index_in"})
_INTEGER_OPS = frozenset({"unscaled", "whole", "date_days", "year"})
# A key set becomes a bitmap over its key range only while that stays dense
# enough; sparser sets are applied after the scan instead.
_MAX_SET_SPAN = 1 << 27


def _conjuncts(ast):
    return _conjuncts(ast[1]) + _conjuncts(ast[2]) if ast[0] == "&" else [ast]


def _referenced(ast, names):
    if isinstance(ast, tuple) and ast:
        if ast[0] == "col":
            names.add(ast[1])
        else:
            for item in ast[1:]:
                _referenced(item, names)
    return names


def _kind(name, transforms, schema):
    # The value a scan term would see: "int" (including days, years and
    # decimal coefficients), "code" (label codes with nulls) or "bool".
    transform = transforms.get(name)
    if transform is None:
        index = schema.get_field_index(name)
        dtype = schema.field(index).type if index >= 0 else None
        return "int" if dtype in (pa.int32(), pa.int64(), pa.date32()) else None
    if transform.op in _INTEGER_OPS:
        return "int"
    if transform.op in _CODE_OPS:
        return "code"
    return "bool" if transform.op in _BOOLEAN_OPS else None


def _plain_int(value):
    return type(value) is int and -2**63 <= value < 2**63


def _term(ast, index_of, kind):
    # One conjunct as a native term, or None to apply it after the scan.
    op = ast[0]
    if op == "col" and kind(ast[1]) == "bool":
        return _Term(index_of(ast[1]), -1, _TERM_TRUE, 0, 0, 0, None)
    if op == "not" and ast[1][0] == "col" and kind(ast[1][1]) == "bool":
        return _Term(index_of(ast[1][1]), -1, _TERM_FALSE, 0, 0, 0, None)
    if op == "is_valid" and ast[1][0] == "col" and kind(ast[1][1]) == "code":
        return _Term(index_of(ast[1][1]), -1, _TERM_VALID, 0, 0, 0, None)
    if op not in _COMPARE:
        return None
    lhs, rhs = ast[1], ast[2]
    if lhs[0] == "lit" and rhs[0] == "col":
        lhs, rhs, op = rhs, lhs, _FLIPPED[op]
    if lhs[0] != "col" or kind(lhs[1]) not in ("int", "code"):
        return None
    if rhs[0] == "lit" and _plain_int(rhs[1]):
        return _Term(index_of(lhs[1]), -1, _COMPARE[op], 0, rhs[1], 0, None)
    if rhs[0] == "col" and kind(rhs[1]) in ("int", "code"):
        return _Term(index_of(lhs[1]), index_of(rhs[1]), _COMPARE[op], 0, 0, 0, None)
    return None


def _key_array(keys):
    if isinstance(keys, Table):
        raise TypeError("isin expects a column of keys, not a table")
    if hasattr(keys, "to_arrow"):
        keys = keys.to_arrow()
    if isinstance(keys, (pa.Array, pa.ChunkedArray)):
        keys = pc.drop_null(keys).to_numpy(zero_copy_only=False)
    values = np.asarray(keys)
    if values.size:
        if not np.issubdtype(values.dtype, np.integer):
            raise TypeError("isin keys must be integers")
        # Both readers use signed int64 keys. Do not let an unsigned key
        # wrap and match an unrelated negative value.
        if values.dtype.kind == "u" and values.dtype.itemsize == 8:
            if int(values.max()) > np.iinfo(np.int64).max:
                raise OverflowError("isin keys must fit in signed int64")
    return values.astype(np.int64, copy=False)


def _key_bitmap(values):
    # (first key, span, bitmap) with bit k set for key first + k, or None
    # when the keys are too spread out. An empty set keeps no row.
    if not values.size:
        return 0, 1, np.zeros(1, np.uint8)
    lo, hi = int(values.min()), int(values.max())
    span = hi - lo + 1
    if span > max(_MAX_SET_SPAN, 64 * values.size):
        return None
    offsets = (values - lo).astype(np.uint64)
    bits = np.zeros((span + 7) // 8, np.uint8)
    np.bitwise_or.at(bits, offsets >> np.uint64(3), (np.uint64(1) << (offsets & np.uint64(7))).astype(np.uint8))
    return lo, span, bits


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
    if hasattr(plugin, "metal_arrow_read_parquet_where"):
        where = plugin.metal_arrow_read_parquet_where
        where.argtypes = [c.c_void_p, c.c_char_p, c.POINTER(_Request), c.c_int32, c.c_int32,
                          c.POINTER(_Term), c.c_int32, c.POINTER(c.c_void_p)]
        where.restype = c.c_int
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


def read_parquet(path, columns=None, *, transforms=None, engine="auto", context=None, filter=None, isin=None):
    """Read selected columns of a local Parquet file into a resident Table.

    Map source names to transforms from metal_arrow.parquet. Unspecified
    columns retain their logical types. The native reader supports flat,
    non-null signed int32/int64 and date32 columns, decimals stored as INT64
    or in up to eight bytes with an explicit transformation, and transformed
    UTF-8 columns. Other projections use PyArrow. Pass engine="native" to
    disallow fallback or engine="pyarrow" to force it.

    filter is an expression over transformed values, and isin maps integer
    columns to the keys to keep. Keys outside signed int64 raise OverflowError.
    A whole() transform checks fractional digits only on retained rows,
    unless the column is used by filter or isin, in which case it must
    be exact on every input row. The native reader evaluates an AND of
    comparisons with integer literals or other columns, Boolean string
    predicates and their negations, is_valid
    on label codes and key sets while decoding, before reading the other
    columns of each row group. Other conditions apply after the scan.
    Columns used only by the filter or isin may be omitted from columns.
    """
    if engine not in ("auto", "native", "pyarrow"):
        raise ValueError("engine must be 'auto', 'native' or 'pyarrow'")
    if isinstance(columns, str):
        raise TypeError("columns must be a sequence of names")
    path = os.fsencode(path)
    if b"\0" in path:
        raise ValueError("invalid Parquet path")
    schema = pq.read_schema(os.fsdecode(path))
    names = schema.names if columns is None else list(columns)
    transforms = dict(transforms or {})
    isin = dict(isin or {})
    if filter is not None and not hasattr(filter, "_ast"):
        raise TypeError("filter must be a metal_arrow expression")
    predicates = _referenced(filter._ast, set()) if filter is not None else set()
    extra = []
    for name in sorted(predicates) + list(isin):
        if name not in names and name not in extra:
            extra.append(name)
    needed = names + extra
    if not names or any(not isinstance(n, str) or "\0" in n for n in needed) or len(set(names)) != len(names):
        raise ValueError("expected unique Parquet column names")
    if not transforms.keys() <= set(needed):
        raise ValueError("transforms must refer to projected or filter columns")
    if not all(isinstance(t, Transform) for t in transforms.values()):
        raise TypeError("expected metal_arrow.parquet transforms")
    ctx = context or get_context()
    keys = {name: _key_array(values) for name, values in isin.items()}
    # Only the predicate columns need to be exact before filtering.
    deferred = {}
    if filter is not None or keys:
        predicates.update(keys)
        deferred = {n: t for n, t in transforms.items() if t.op == "whole" and t.scale and n not in predicates}
    # Large membership sets benefit from Arrow's hash table. The native
    # comparisons target small sets evaluated against a local dictionary.
    small_sets = all(len(t.args) <= 64 for t in transforms.values())
    plugin = None if engine == "pyarrow" or not small_sets else _plugin(ctx.lib)
    if plugin is not None:
        result = _native_read(ctx, plugin, path, names, extra, transforms, schema, filter, keys, deferred)
        if result is not None:
            return result
    if engine == "native":
        raise NotImplementedError("native Parquet reader unavailable or projection unsupported")
    with pq.ParquetFile(os.fsdecode(path)) as source:
        if any(source.schema_arrow.get_field_index(n) < 0 for n in needed):
            raise ValueError("missing or ambiguous Parquet column")
        data = source.read(columns=needed).select(needed)
    for name, transform in transforms.items():
        if name not in deferred:
            data = data.set_column(data.schema.get_field_index(name), name, transform(data[name]))
    if keys:
        mask = None
        for name, values in keys.items():
            hit = pc.is_in(pc.cast(data[name], pa.int64()), value_set=pa.array(values, pa.int64()))
            mask = hit if mask is None else pc.and_(mask, hit)
        data = data.filter(mask)
    result = table(data, context=ctx)
    if filter is not None:
        result = result.filter(filter)
    if deferred:
        result = result.with_columns({n: t(result[n].to_arrow(chunked=True)) for n, t in deferred.items()})
    return result.select(*names) if extra else result


def _call(ctx, fn, *args):
    out = c.c_void_p()
    with ctx.borrow() as handle:
        status = fn(handle, *args, c.byref(out))
        if status == f.OK:
            return Table._from_handle(ctx, out.value)
        if status != f.ENOTSUP:
            try:
                ctx.check(status)
            except NativeError as exc:
                if status == f.EINVAL:
                    raise ValueError(str(exc)) from exc
                raise
    return None


def _native_read(ctx, plugin, path, names, extra, transforms, schema, filter, keys, deferred):
    # Returns None when the native reader declines the projection.
    if filter is None and not keys:
        requests = (_Request * len(names))(*(_request(n, transforms.get(n)) for n in names))
        return _call(ctx, plugin.metal_arrow_read_parquet, path, requests, len(names))
    if not hasattr(plugin, "metal_arrow_read_parquet_where"):
        return None
    residual, terms, pinned, late_keys = [], [], [], {}

    def kind(name):
        return _kind(name, transforms, schema)

    fields = names + extra
    index_of = fields.index
    for ast in _conjuncts(filter._ast) if filter is not None else []:
        term = _term(ast, index_of, kind)
        if term is None:
            residual.append(ast)
        else:
            terms.append(term)
    for name, values in keys.items():
        bitmap = _key_bitmap(values) if kind(name) in ("int", "code") else None
        if bitmap is None:
            late_keys[name] = values
            continue
        lo, span, bits = bitmap
        pinned.append(bits)
        terms.append(_Term(index_of(name), -1, _TERM_IN_SET, 0, lo, span, bits.ctypes.data))
    # Columns needed after the scan stay in the output until then.
    later = set(late_keys)
    for ast in residual:
        _referenced(ast, later)
    if terms and any(n in later and t.op == "whole" and t.scale for n, t in transforms.items()):
        # A residual predicate needs all its decimal inputs checked. Don't
        # discard rows through native terms until that check has run.
        terms = []
        residual = [] if filter is None else [filter._ast]
        late_keys = keys
        later.update(extra)
    if not residual and not late_keys:
        deferred = {}
    if deferred:
        # The native reader cannot know which rows survive a later filter.
        # Carry their exact signed coefficients until the final selection.
        transforms = {**transforms, **{n: unscaled(t.scale) for n, t in deferred.items()}}
    shown = names + [name for name in extra if name in later]
    fields = shown + [name for name in extra if name not in later]
    order = {name: i for i, name in enumerate(fields)}
    for term in terms:
        term.field = order[(names + extra)[term.field]]
        if term.other >= 0:
            term.other = order[(names + extra)[term.other]]
    requests = (_Request * len(fields))(*(_request(n, transforms.get(n)) for n in fields))
    array = (_Term * max(len(terms), 1))(*terms)
    result = _call(ctx, plugin.metal_arrow_read_parquet_where, path, requests, len(fields), len(shown),
                   array, len(terms))
    del pinned
    if result is None:
        return None
    for name, values in late_keys.items():
        wanted = table(pa.table({name: pa.array(values, pa.int64())}), context=ctx)
        result = result.join(wanted, name, how="semi")
    if residual:
        ast = residual[0]
        for item in residual[1:]:
            ast = ("&", ast, item)
        result = result.filter(_expr(ast))
    if deferred:
        converted = {}
        for name, transform in deferred.items():
            dtype = pa.decimal64(18, transform.scale)
            values = result[name].to_arrow(chunked=True)
            decimals = pa.chunked_array([chunk.view(dtype) for chunk in values.chunks], type=dtype)
            converted[name] = transform(decimals)
        result = result.with_columns(converted)
    return result.select(*names) if len(shown) > len(names) else result


def _expr(ast):
    from .relational import Expr
    return Expr(ast)
