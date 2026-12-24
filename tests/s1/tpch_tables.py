"""TPC-H tables for tests: rows as tuples, written with a chosen layout for every row group."""

from collections import namedtuple
import inspect
import struct

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

# As DuckDB stores a column chunk: in one version 1 page. Newer versions of PyArrow write version 2 pages of 20,000 rows
# if nobody asks for anything else.
SINGLE_PAGES = {"data_page_version": "1.0"}
if "max_rows_per_page" in inspect.signature(pq.write_table).parameters:
    SINGLE_PAGES["max_rows_per_page"] = 1 << 30

# Money and quantities are in hundredths, dates in days since 1970.
Order = namedtuple("Order", "key customer status price day priority comment")
Line = namedtuple("Line", "order supplier quantity price discount shipped committed received mode")
Customer = namedtuple("Customer", "key name phone balance")
Supplier = namedtuple("Supplier", "key name nation")
Nation = namedtuple("Nation", "key name region")

NUMBER, MONEY, DAY, TEXT = pa.int64(), pa.decimal128(15, 2), pa.date32(), pa.string()
TABLES = {
    "orders": (Order, {"o_orderkey": NUMBER, "o_custkey": NUMBER, "o_orderstatus": TEXT, "o_totalprice": MONEY,
                       "o_orderdate": DAY, "o_orderpriority": TEXT, "o_comment": TEXT}),
    "lineitem": (Line, {"l_orderkey": NUMBER, "l_suppkey": NUMBER, "l_quantity": MONEY, "l_extendedprice": MONEY,
                        "l_discount": MONEY, "l_shipdate": DAY, "l_commitdate": DAY, "l_receiptdate": DAY,
                        "l_shipmode": TEXT}),
    "customer": (Customer, {"c_custkey": NUMBER, "c_name": TEXT, "c_phone": TEXT, "c_acctbal": MONEY}),
    "supplier": (Supplier, {"s_suppkey": NUMBER, "s_name": TEXT, "s_nationkey": NUMBER}),
    "nation": (Nation, {"n_nationkey": NUMBER, "n_name": TEXT, "n_regionkey": NUMBER}),
}
# The benchmark's writers store these with a dictionary, and all others as they are.
FEW_VALUES = ("o_orderstatus", "o_orderdate", "o_orderpriority", "l_quantity", "l_discount", "l_shipdate",
              "l_commitdate", "l_receiptdate", "l_shipmode")


def array(values, kind):
    """An Arrow array without nulls from Python values or a NumPy array."""
    if kind == TEXT:
        return pa.array(values, TEXT)
    if kind == DAY:
        return pa.array(np.asarray(values, np.int32)).cast(DAY)
    values = np.asarray(values, np.int64)
    if kind == NUMBER:
        return pa.array(values)
    # A decimal is a 128-bit number: the low half, then the sign in all bits of the high half.
    return pa.Array.from_buffers(kind, len(values), [None, pa.py_buffer(np.stack([values, values >> 63], 1).tobytes())])


def table(name, rows, required=False):
    fields = TABLES[name][1]
    columns = list(zip(*rows)) if rows else [()] * len(fields)
    return pa.table([array(values, kind) for values, kind in zip(columns, fields.values())],
                    pa.schema([pa.field(k, kind, nullable=not required) for k, kind in fields.items()]))


def write_table(path, columns, sizes=None, *, dictionary=FEW_VALUES, codec="zstd", **options):
    """Writes row groups of these sizes, which may be none, or a single one. `dictionary` and `codec` hold for all of
    them, or are functions of the row group's number. Each column of a row group is one page, unless `options` tell
    otherwise."""
    sizes = [len(columns)] if sizes is None else sizes
    assert sum(sizes) == len(columns)
    chosen = [tuple(v(i) if callable(v) else v for v in (dictionary, codec)) for i in range(len(sizes))]
    options = {"store_decimal_as_integer": True, "data_page_size": 1 << 30, "write_batch_size": 1 << 30,
               "dictionary_pagesize_limit": 1 << 30, **SINGLE_PAGES, **options}
    pieces, begin = [], 0
    for size in sizes:
        pieces.append(columns.slice(begin, size))
        begin += size
    files, begin = [], 0
    while begin < len(sizes) or not files:  # a file for each series of row groups that are stored alike
        end = begin + 1
        while end < len(sizes) and chosen[end] == chosen[begin]:
            end += 1
        sink = pa.BufferOutputStream()
        names, codec = chosen[begin] if sizes else (False, "none")
        names = names if isinstance(names, bool) else [n for n in names if n in columns.column_names]
        with pq.ParquetWriter(sink, columns.schema, use_dictionary=names, compression=codec, **options) as writer:
            for piece in pieces[begin:end]:
                writer.write_table(piece, row_group_size=max(len(piece), 1))
        files.append(sink.getvalue().to_pybytes())
        begin = end
    path.write_bytes(files[0] if len(files) == 1 else joined(files))


def without_index_bits(path):
    """Changes a file without compression: where a dictionary has a single value, its indices no longer take one bit,
    but none. Returns how many column chunks that are."""
    data, changes = bytearray(path.read_bytes()), 0
    metadata = pq.read_metadata(path)
    for group in map(metadata.row_group, range(metadata.num_row_groups)):
        for column in map(group.column, range(group.num_columns)):
            if column.dictionary_page_offset is None:
                continue
            # The page ends with the width of the indices and one run: twice its length in groups of seven bits, and
            # the index. The new run has no index, so its length takes one more byte.
            length, rest = bytearray(), 2 * group.num_rows
            while rest > 127:
                length.append(rest & 127 | 128)
                rest >>= 7
            end = column.dictionary_page_offset + column.total_compressed_size
            place = slice(end - len(length) - 3, end)
            if data[place] == bytes([1, *length, rest, 0]):
                data[place] = bytes([0, *length, rest | 128, 0])
                changes += 1
    path.write_bytes(data)
    return changes


def joined(files):
    """One Parquet file with the row groups of several that have the same columns."""
    out, total = bytearray(), None
    for data in files:
        size, = struct.unpack("<I", data[-8:-4])
        footer = moved(data[-8 - size:-8], len(out))
        metadata = pq.read_metadata(pa.BufferReader(b"PAR1" + footer + struct.pack("<I", len(footer)) + b"PAR1"))
        if total:
            total.append_row_groups(metadata)
        else:
            total = metadata
        out += data
    footer = pa.BufferOutputStream()
    total.write_metadata_file(footer)
    return bytes(out) + footer.getvalue().to_pybytes()[4:]


# Where a footer names a place in the file: field numbers from the outside to the inside.
PLACES = {(4, 5), (4, 1, 2), (4, 1, 3, 9), (4, 1, 3, 10), (4, 1, 3, 11)}


def moved(footer, distance):
    """A copy of a footer, which is in Thrift's compact format, with all places moved by `distance` bytes."""
    out, at = bytearray(), 0

    def take(size):
        nonlocal at
        at += size
        return footer[at - size:at]

    def number():
        value = shift = 0
        while True:
            byte, = take(1)
            value |= (byte & 127) << shift
            shift += 7
            if byte < 128:
                return value

    def put(value):
        while value > 127:
            out.append(value & 127 | 128)
            value >>= 7
        out.append(value)

    def copy(kind, path):
        if kind in (4, 5, 6):  # an integer; positive ones are stored doubled
            value = number()
            put(value + 2 * distance if value and path in PLACES else value)
        elif kind == 8:  # bytes
            size = number()
            put(size)
            out.extend(take(size))
        elif kind == 9:  # a list
            head, = take(1)
            out.append(head)
            size = head >> 4
            if size == 15:
                size = number()
                put(size)
            for _ in range(size):
                copy(3 if head & 15 in (1, 2) else head & 15, path)
        elif kind == 12:  # a structure
            field = 0
            while head := take(1)[0]:
                out.append(head)
                assert head >> 4, "fields are close together in a footer"
                field += head >> 4
                copy(head & 15, (*path, field))
            out.append(0)
        elif kind in (3, 7):  # a byte or a floating-point number
            out.extend(take(1 if kind == 3 else 8))
        else:
            assert kind in (1, 2)  # a truth value, which has no bytes of its own

    copy(12, ())
    assert at == len(footer)
    return bytes(out)
