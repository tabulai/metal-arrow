"""Joins the row groups of several Parquet files that have the same columns.

PyArrow writes all row groups of a file with the same options. Other writers choose the encoding for each
row group, so a column may have a dictionary in one and plain values in the next. join() makes such files.
"""

import struct

# Types of values in a footer. True and false (1 and 2) have no bytes of their own.
BYTE, INTEGERS, DOUBLE, BINARY, LIST, STRUCT = 3, (4, 5, 6), 7, 8, 9, 12


class _Reader:
    """Reads a struct as {field: (type, value)} and a list as (type of its values, values)."""

    def __init__(self, data):
        self.data, self.at = data, 0

    def take(self, size):
        self.at += size
        return self.data[self.at - size:self.at]

    def varint(self):
        value = shift = 0
        while True:
            byte = self.take(1)[0]
            value |= (byte & 127) << shift
            if byte < 128:
                return value
            shift += 7

    def read(self, kind):
        if kind in INTEGERS:
            number = self.varint()
            return number >> 1 ^ -(number & 1)
        if kind == LIST:
            head = self.take(1)[0]
            size = head >> 4 if head >> 4 < 15 else self.varint()
            return head & 15, [self.read(head & 15) for _ in range(size)]
        if kind == STRUCT:
            fields, field = {}, 0
            while head := self.take(1)[0]:
                field = field + (head >> 4) if head >> 4 else self.read(INTEGERS[0])
                fields[field] = head & 15, self.read(head & 15)
            return fields
        return self.take(self.varint() if kind == BINARY else {BYTE: 1, DOUBLE: 8}.get(kind, 0))


def _varint(number):
    out = bytearray()
    while number > 127:
        out.append(number & 127 | 128)
        number >>= 7
    return bytes([*out, number])


def _store(kind, value):
    if kind in INTEGERS:
        return _varint(value << 1 if value >= 0 else ~value << 1 | 1)
    if kind == LIST:
        of, values = value
        head = [len(values) << 4 | of] if len(values) < 15 else [15 << 4 | of, *_varint(len(values))]
        return bytes(head) + b"".join(_store(of, v) for v in values)
    if kind == STRUCT:
        out, before = b"", 0
        for field, (of, v) in value.items():
            out += bytes([field - before << 4 | of]) + _store(of, v)
            before = field
        return out + b"\0"
    return (_varint(len(value)) if kind == BINARY else b"") + value


def join(files):
    """The bytes of one file with the row groups of all `files`, which are bytes too."""
    pages, rows, groups = b"PAR1", 0, []
    for data in files:
        size, = struct.unpack("<I", data[-8:-4])
        footer = _Reader(data[-8 - size:-8]).read(STRUCT)
        moved = len(pages) - 4
        for group in footer[4][1][1]:
            for chunk in group[1][1][1]:
                # The places of the chunk, its values and its dictionary.
                for fields, field in ((chunk, 2), (chunk[3][1], 9), (chunk[3][1], 11)):
                    if field in fields:
                        fields[field] = fields[field][0], fields[field][1] + moved
            groups.append(group)
        rows += footer[3][1]
        pages += data[4:-8 - size]
    footer[3] = footer[3][0], rows
    footer[4] = LIST, (STRUCT, groups)
    raw = _store(STRUCT, footer)
    return pages + raw + struct.pack("<I", len(raw)) + b"PAR1"
