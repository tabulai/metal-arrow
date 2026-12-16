"""Timed Parquet and type adapters for the Metal Arrow TPC-H plans."""

from datetime import date
from decimal import Decimal
from time import perf_counter_ns

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import metal_arrow as ma
from metal_arrow import parquet as mp

# The runner executes one plan at a time. Track wall time inside read()
# separately to distinguish the scan and bridge costs from the rest.
input_ns = {"parquet": 0, "conversion": 0, "import": 0}
input_pool = None
scan_enabled = False
scan_stats = {"scan": 0, "native_scans": 0, "fallback_scans": 0}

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


def read(root, table, columns, *, whole_columns=False, **transforms):
    names = columns.split()
    start = perf_counter_ns()
    path = root / f"{table}.parquet"
    if scan_enabled:
        mapping = _scan_transforms(names, transforms)
        if mapping is not None:
            result = ma.read_parquet(path, names, transforms=mapping, engine="native")
            scan_stats["scan"] += perf_counter_ns() - start
            scan_stats["native_scans"] += 1
            return result
        scan_stats["fallback_scans"] += 1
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
    input_ns["parquet"] += loaded - start
    input_ns["conversion"] += converted - loaded
    input_ns["import"] += perf_counter_ns() - converted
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
