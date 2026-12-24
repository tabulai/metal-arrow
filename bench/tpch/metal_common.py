"""Timed Parquet and type adapters for the Metal Arrow TPC-H plans."""

from concurrent.futures import ThreadPoolExecutor
from datetime import date
from decimal import Decimal
from hashlib import sha256
import threading
from time import perf_counter_ns

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import metal_arrow as ma
from metal_arrow import parquet as mp
from metal_arrow._ffi import library_path

# The runner executes one plan at a time. Track wall time inside read()
# separately to distinguish the scan and bridge costs from the rest.
input_ns = {"parquet": 0, "conversion": 0, "import": 0}
input_pool = None
scan_enabled = False
scan_stats = {"scan": 0, "native_scans": 0, "fallback_scans": 0}
# Prefetched reads update the counters from worker threads. Their times can
# overlap, so the input breakdown may then exceed its share of wall time.
_stats_lock = threading.Lock()
_prefetch_pool = None
_route = threading.local()


def library_checksums():
    """SHA-256 of the Metal Arrow library in use and of the Parquet readers next to it, which tell two builds apart."""
    return {path.name: sha256(path.read_bytes()).hexdigest() for path in sorted(library_path().parent.glob("libmetalarrow*.dylib"))}


def used_fused(result):
    """Record the private query route before any older reduction can run."""
    _route.fused = result is not None
    return _route.fused


def take_route(n):
    """Report one plan invocation outside its timer, including declined inputs."""
    fused = getattr(_route, "fused", None)
    if fused is None:
        raise RuntimeError(f"Q{n:02d} did not attempt its fused route")
    del _route.fused
    if fused:
        return "fused"
    # The wrapper returns None both for missing symbols and for ENOTSUP.
    if not hasattr(mp._plugin(ma.get_context().lib), f"metal_arrow_tpch_q{n:02d}"):
        return "fallback_missing_symbol"
    return "fallback_unsupported"


def _count(stats, **amounts):
    with _stats_lock:
        for key, value in amounts.items():
            stats[key] += value

# Fixed dbgen schema. Choose a path without opening the file twice. Unlisted
# columns (including raw strings) and custom PyArrow transforms use the
# existing parallel adapter for that table only.
_INTEGERS = {
    "c_custkey", "c_nationkey", "l_orderkey", "l_partkey", "l_suppkey", "l_linenumber",
    "n_nationkey", "n_regionkey", "o_orderkey", "o_custkey", "o_shippriority",
    "p_partkey", "p_size", "ps_partkey", "ps_suppkey", "ps_availqty", "r_regionkey",
    "s_suppkey", "s_nationkey",
}
_DECIMALS = {
    "c_acctbal", "l_extendedprice", "l_discount", "l_tax", "o_totalprice",
    "p_retailprice", "ps_supplycost", "s_acctbal",
}
_DATES = {"l_shipdate", "l_commitdate", "l_receiptdate", "o_orderdate"}


def _scan_transforms(names, transforms):
    result = {}
    for name in names:
        if name in transforms:
            if not isinstance(transforms[name], mp.Transform):
                return None
            result[name] = transforms[name]
        elif name == "l_quantity":
            result[name] = mp.whole(scale=2)
        elif name in _DECIMALS:
            result[name] = mp.unscaled(scale=2)
        elif name in _DATES:
            result[name] = mp.date_days()
        elif name not in _INTEGERS:
            return None
    return result


def day(iso):
    return (date.fromisoformat(iso) - date(1970, 1, 1)).days


def revenue():
    return ma.col("l_extendedprice") * (100 - ma.col("l_discount"))


def _hundredths(column):
    # dbgen DECIMAL(15,2) has no nulls and its unscaled integer always fits
    # in the low signed 64 bits of Arrow's little-endian Decimal128 storage.
    if column.type != pa.decimal128(15, 2) or column.null_count:
        raise ValueError("Expected non-null dbgen DECIMAL(15,2)")
    out = np.empty(len(column), dtype=np.int64)
    start = 0
    for chunk in column.chunks:
        words = np.frombuffer(chunk.buffers()[1], dtype="<i8", count=2 * len(chunk), offset=16 * chunk.offset)
        out[start:start + len(chunk)] = words[::2]
        start += len(chunk)
    return out


def _convert(name, arr, transform):
    if transform:
        return transform(arr)
    values = _hundredths(arr)
    if name == "l_quantity":  # dbgen quantities are integral
        values //= 100
    return pa.array(values)


def _filter_columns(where, keys):
    names = set(keys or ())
    stack = [where._ast] if where is not None else []
    while stack:
        node = stack.pop()
        if isinstance(node, tuple) and node:
            if node[0] == "col":
                names.add(node[1])
            else:
                stack.extend(node[1:])
    return names


def read(root, table, columns, *, whole_columns=False, where=None, keys=None, **transforms):
    """Read columns, optionally keeping only rows that pass `where` and whose
    integer columns hold one of `keys[name]`. Filter-only columns may be
    omitted from `columns`; the native reader drops them after the scan."""
    names = columns.split()
    extra = sorted(_filter_columns(where, keys) - set(names))
    start = perf_counter_ns()
    path = root / f"{table}.parquet"
    if scan_enabled:
        mapping = _scan_transforms(names + extra, transforms)
        if mapping is not None:
            result = ma.read_parquet(path, names, transforms=mapping, engine="native", filter=where, isin=keys)
            _count(scan_stats, scan=perf_counter_ns() - start, native_scans=1)
            return result
        _count(scan_stats, fallback_scans=1)
    result = _read_arrow(path, names + extra, start, whole_columns, transforms)
    for name, values in (keys or {}).items():
        values = values.to_arrow() if hasattr(values, "to_arrow") else pa.array(values)
        result = result.join(ma.table(pa.table({name: values})), name, how="semi")
    if where is not None:
        result = result.filter(where)
    return result.select(*names) if extra else result


def _read_arrow(path, names, start, whole_columns, transforms):
    raw = pq.read_table(path, columns=names)
    loaded = perf_counter_ns()
    arrays, pending = {}, {}
    for name in names:
        arr = raw[name]
        if name in transforms or pa.types.is_decimal(arr.type):
            transform = transforms.get(name)
            if input_pool is not None and not whole_columns and arr.num_chunks >= 4:
                # Split only independent casts and predicates. Gather the
                # converted batches in source order.
                chunks = arr.chunks
                pending[name] = [
                    input_pool.submit(_convert, name, pa.chunked_array(chunks[i:i+4]), transform)
                    for i in range(0, len(chunks), 4)
                ]
            else:
                arr = _convert(name, arr, transform)
        elif pa.types.is_date32(arr.type):
            arr = pc.cast(arr, pa.int32())
        arrays[name] = arr
    for name, futures in pending.items():
        pieces = []
        for future in futures:
            part = future.result()
            pieces.extend(part.chunks if isinstance(part, pa.ChunkedArray) else [part])
        arrays[name] = pa.chunked_array(pieces)
    prepared = pa.table(arrays)
    converted = perf_counter_ns()
    result = ma.table(prepared)
    _count(input_ns, parquet=loaded - start, conversion=converted - loaded, **{"import": perf_counter_ns() - converted})
    return result


def prefetch(root, table, columns, **transforms):
    """Start read() on a worker thread and return its future.

    Native reads and PyArrow release the GIL, and every table shares the
    process context. Prefetch an independent input at the start of a plan
    so its decoding overlaps the rest of the plan; call result() to use it.
    """
    global _prefetch_pool
    with _stats_lock:
        if _prefetch_pool is None:
            _prefetch_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="tpch-prefetch")
    return _prefetch_pool.submit(read, root, table, columns, **transforms)


def read_matching(root, table, columns, key, values):
    """Read only the rows whose integer `key` is in `values`.

    The PyArrow dataset scanner skips row groups whose min/max statistics
    exclude every wanted key and decodes the rest in parallel. Groups
    without statistics are still read and filtered, so no row is missed.
    Use this to fetch wide descriptive columns after a plan has reduced
    the result to a few keys.
    """
    names = columns.split()
    start = perf_counter_ns()
    wanted = np.unique(np.asarray(values, dtype=np.int64)).tolist()
    raw = pq.read_table(root / f"{table}.parquet", columns=names, filters=[(key, "in", wanted)]) if wanted else \
        pq.read_schema(root / f"{table}.parquet").empty_table().select(names)
    loaded = perf_counter_ns()
    arrays = {}
    for name in names:
        arr = raw[name]
        if pa.types.is_decimal(arr.type):
            arr = _convert(name, arr, None)
        elif pa.types.is_date32(arr.type):
            arr = pc.cast(arr, pa.int32())
        arrays[name] = arr
    prepared = pa.table(arrays)
    converted = perf_counter_ns()
    result = ma.table(prepared)
    _count(input_ns, parquet=loaded - start, conversion=converted - loaded, **{"import": perf_counter_ns() - converted})
    return result


def finish(tbl, **scales):
    out = tbl.to_arrow() if isinstance(tbl, ma.Table) else tbl
    for name, scale in scales.items():
        col = out[name]
        if scale == "date":
            values = col.cast(pa.int32()).cast(pa.date32())
        elif pa.types.is_floating(col.type):
            values = pc.divide(col, 10.0 ** scale)
        else:
            values = pa.array([None if x is None else Decimal(x).scaleb(-scale) for x in col.to_pylist()],
                              type=pa.decimal128(38, scale))
        out = out.set_column(out.schema.get_field_index(name), name, values)
    return out
