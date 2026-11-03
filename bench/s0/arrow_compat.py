"""Explicit S0 Arrow empty-chunk compatibility boundary; no global patches.

PyArrow 20 can import a zero-length sliced array with a nonzero offset but a
zero-sized values buffer. Later concatenate/take attempts to slice that buffer
at the nonzero byte offset. Replace only empty chunks with equivalent offset-0
arrays after import. Nonempty buffers and dictionary payloads remain borrowed.

This is a reference compatibility route, not a Metal Arrow/S1 implementation.
"""

from __future__ import annotations


def _empty_like(array, pa):
    """An empty array of the identical type, including nested dictionaries."""
    if len(array):
        raise ValueError("empty normalization requires a zero-length array")
    dtype = array.type
    if isinstance(array, pa.ExtensionArray):
        return pa.ExtensionArray.from_storage(dtype, _empty_like(array.storage, pa))
    if pa.types.is_dictionary(dtype):
        return pa.DictionaryArray.from_arrays(
            pa.array([], type=dtype.index_type), array.dictionary, ordered=dtype.ordered
        )
    if pa.types.is_struct(dtype):
        return pa.StructArray.from_arrays(
            [_empty_like(array.field(index), pa) for index in range(dtype.num_fields)],
            fields=list(dtype),
        )
    if pa.types.is_fixed_size_list(dtype):
        values = _empty_like(array.values.slice(0, 0), pa)
        return pa.FixedSizeListArray.from_arrays(values, type=dtype)
    if pa.types.is_list(dtype) or pa.types.is_large_list(dtype):
        large = pa.types.is_large_list(dtype)
        offsets = pa.array([0], type=pa.int64() if large else pa.int32())
        values = _empty_like(array.values.slice(0, 0), pa)
        cls = pa.LargeListArray if large else pa.ListArray
        return cls.from_arrays(offsets, values, type=dtype)
    if (pa.types.is_union(dtype) or pa.types.is_map(dtype)
            or pa.types.is_run_end_encoded(dtype)
            or pa.types.is_list_view(dtype) or pa.types.is_large_list_view(dtype)):
        raise NotImplementedError(f"S0 empty-chunk normalization does not cover {dtype}")
    return pa.array([], type=dtype)


def _buffers(array, pa):
    """Unique logical buffer spans, including dictionary payload owners."""
    result = {(buffer.address, buffer.size) for buffer in array.buffers()
              if buffer is not None and buffer.size}
    dtype = array.type
    if isinstance(array, pa.ExtensionArray):
        result.update(_buffers(array.storage, pa))
    elif pa.types.is_dictionary(dtype):
        result.update(_buffers(array.dictionary, pa))
    elif pa.types.is_struct(dtype):
        for index in range(dtype.num_fields):
            result.update(_buffers(array.field(index), pa))
    elif (pa.types.is_list(dtype) or pa.types.is_large_list(dtype)
          or pa.types.is_fixed_size_list(dtype)):
        result.update(_buffers(array.values, pa))
    return result


def _layout(table):
    return [[{"length": len(chunk), "offset": chunk.offset} for chunk in column.chunks]
            for column in table.columns]


def normalize_empty_chunks(table):
    """Return ``(table, report)`` with empty chunks recursively offset-zero.

    Chunk count/order/lengths are preserved relative to this input Table.
    Dictionary payloads and every nonempty chunk are retained without copying.
    New empty-array objects and small zero-offset buffers are permitted and
    reported. This function does not alter a producer or install a monkeypatch.
    """
    import pyarrow as pa

    if not isinstance(table, pa.Table):
        raise TypeError("normalize_empty_chunks requires a pyarrow.Table")
    before = _layout(table)
    columns, changes, new_buffers = [], [], set()
    for column_index, column in enumerate(table.columns):
        chunks = []
        for chunk_index, chunk in enumerate(column.chunks):
            if len(chunk):
                chunks.append(chunk)
                continue
            replacement = _empty_like(chunk, pa)
            if replacement.type != chunk.type or replacement.offset != 0:
                raise AssertionError("empty normalization changed dtype or retained an offset")
            new_buffers.update(_buffers(replacement, pa) - _buffers(chunk, pa))
            changes.append({"column": column_index, "chunk": chunk_index,
                            "old_offset": chunk.offset, "new_offset": 0,
                            "type": str(chunk.type)})
            chunks.append(replacement)
        columns.append(pa.chunked_array(chunks, type=column.type))
    normalized = pa.Table.from_arrays(columns, schema=table.schema) if changes else table
    normalized.validate(full=True)
    after = _layout(normalized)
    if [[item["length"] for item in c] for c in before] != [[item["length"] for item in c] for c in after]:
        raise AssertionError("empty normalization changed chunk boundaries")
    return normalized, {
        "policy": "canonicalize_empty_chunks_after_import_v1",
        "input_chunk_layout": before,
        "output_chunk_layout": after,
        "normalized_chunks": changes,
        "chunk_count_and_lengths_preserved": True,
        "schema_metadata_preserved": normalized.schema.equals(table.schema, check_metadata=True),
        "normalization_payload_copied_bytes": 0,
        "normalization_new_logical_buffer_bytes": sum(size for _, size in new_buffers),
        "metadata_objects_allocated": bool(changes),
        "nonempty_buffers_retained": True,
        "copy_accounting_scope": "normalization only; producer-side export conversions are not observable",
    }


def import_arrow_table(producer):
    """Public C-stream import followed by explicit empty-chunk normalization.

    Accept a Table or an Arrow C-stream producer. PyArrow may align different
    column chunks while importing the stream; the report describes the actual
    imported chunks, not unobservable producer chunking. The returned arrays
    retain imported payload ownership after the producer is deleted.
    """
    import pyarrow as pa

    if not isinstance(producer, pa.Table) and not callable(getattr(producer, "__arrow_c_stream__", None)):
        raise TypeError("expected pyarrow.Table or Arrow C-stream producer")
    imported = pa.table(producer)
    normalized, report = normalize_empty_chunks(imported)
    report["import_route"] = "table" if isinstance(producer, pa.Table) else "public_arrow_c_stream"
    report["producer_chunking_claimed_preserved"] = isinstance(producer, pa.Table)
    report["pyarrow_version"] = pa.__version__
    return normalized, report
