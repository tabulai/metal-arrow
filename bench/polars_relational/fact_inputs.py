"""Immutable input layout for the fresh fact benchmark, independent of the adapter."""
import os

import polars as pl
import pyarrow as pa


_PAGE = os.sysconf("SC_PAGE_SIZE")
_GUARD = bytes(_PAGE)
_COLUMNS = ("customer_id", "amount")


def _freeze_chunk(chunk):
    """Copy a logical Int64 slice once into one guarded, immutable bytes owner."""
    length = len(chunk)
    validity, values = chunk.buffers()
    if not length:
        return pa.array([], type=pa.int64()), b""
    values = values.slice(chunk.offset * 8, length * 8)
    bitmap_size = (length + 7) // 8 if chunk.null_count else 0
    bitmap_parts = []
    if bitmap_size:
        if chunk.offset % 8:
            # Arrow repacks a sliced bitmap at bit zero, reading only the source slice.
            validity = chunk.is_valid().buffers()[1]
        else:
            validity = validity.slice(chunk.offset // 8, bitmap_size)
        bitmap = memoryview(validity).cast("B")
        if length % 8:
            # A shared last byte can contain bits for rows beyond a slice.
            bitmap_parts.extend((bitmap[:-1], bytes([bitmap[-1] & ((1 << (length % 8)) - 1)])))
        else:
            bitmap_parts.append(bitmap)
    align = bytes((-bitmap_size) % 8)
    # The guard on each side lets Metal page-round the interior values/bitmap
    # without touching any storage outside the immutable allocation.
    owner = b"".join((_GUARD, *bitmap_parts, align, values, _GUARD))
    backing = pa.py_buffer(owner)
    valid_buffer = backing.slice(_PAGE, bitmap_size) if bitmap_size else None
    value_buffer = backing.slice(_PAGE + bitmap_size + len(align), values.size)
    frozen = pa.Array.from_buffers(pa.int64(), length, [valid_buffer, value_buffer], null_count=chunk.null_count)
    return frozen, owner


def freeze_fact(fact):
    """Project the two fact columns. Preserve chunk cuts and return their exact bytes owners."""
    columns, owners = [], []
    for name in _COLUMNS:
        column = fact[name]
        if column.dtype != pl.Int64:
            raise TypeError(f"{name} must be Int64")
        chunks = []
        for chunk in pa.chunked_array(column).iterchunks():
            frozen, owner = _freeze_chunk(chunk)
            chunks.append(frozen)
            owners.append(owner)
        columns.append(pl.from_arrow(pa.chunked_array(chunks, type=pa.int64()), rechunk=False).rename(name))
    return pl.DataFrame(columns), tuple(owners)


def immutable_fact_bytes(fact, owners):
    """Verify Polars exports alias the expected owned pages; count logical bytes outside timing."""
    chunks = [chunk for name in _COLUMNS for chunk in pa.chunked_array(fact[name]).iterchunks()]
    total = 0
    for chunk, owner in zip(chunks, owners, strict=True):
        if type(owner) is not bytes or chunk.offset != 0:
            raise AssertionError("immutable fixture requires an exact bytes owner and normalized slice")
        if not len(chunk):
            continue
        base = pa.py_buffer(owner).address
        validity, values = chunk.buffers()
        bitmap_size = (len(chunk) + 7) // 8 if chunk.null_count else 0
        for buf, size, offset in ((validity, bitmap_size, _PAGE),
                                  (values, len(chunk) * 8, _PAGE + bitmap_size + (-bitmap_size) % 8)):
            if size:
                if buf is None or buf.size < size or buf.address != base + offset:
                    raise AssertionError("fact buffer is not backed by its declared immutable owner")
                first_page = buf.address // _PAGE * _PAGE
                end_page = (buf.address + size + _PAGE - 1) // _PAGE * _PAGE
                if first_page < base or end_page > base + len(owner):
                    raise AssertionError("rounded fact pages exceed the immutable allocation")
                total += size
            elif buf is not None:
                raise AssertionError("unexpected buffer on a normalized fact chunk")
    return total
