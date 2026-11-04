"""Keeps PyArrow columns resident as native chunked columns between calls.

pandas Arrow-backed columns are immutable ``pa.ChunkedArray`` values. The cache
maps a column to the native chunked column holding the same rows, so that a
column used by several operations (or produced by an earlier native operation
and exported back to PyArrow) is imported once.

The key is the column's type plus the address, offset and length of every
buffer of every chunk. Each entry keeps a strong reference to its PyArrow
column, so those buffers cannot be freed and their addresses cannot be reused
by a different column while the entry exists. Entries are evicted least
recently used first once their bytes exceed the budget
(``MA_RESIDENCY_BYTES``, default half of the native memory limit).
"""
import os
import threading
from collections import OrderedDict

_lock = threading.RLock()
_entries = OrderedDict()   # key -> [chunked pa.ChunkedArray, native handle, context, nbytes]
_bytes = 0
stats = {"hits": 0, "misses": 0, "imported_bytes": 0, "registered": 0, "evictions": 0}


def _budget(context):
    if os.environ.get("MA_RESIDENCY_BYTES"):
        return int(os.environ["MA_RESIDENCY_BYTES"])
    from ._context import _default_memory_limit
    return _default_memory_limit() // 2


def _buffers(array):
    parts = [array.offset, len(array)]
    for buffer in array.buffers():
        parts.append(0 if buffer is None else buffer.address)
        parts.append(0 if buffer is None else buffer.size)
    if hasattr(array, "dictionary"):
        parts.append(_buffers(array.dictionary))
    return tuple(parts)


def key(chunked):
    return (str(chunked.type), chunked.num_chunks, tuple(_buffers(chunk) for chunk in chunked.chunks))


def _nbytes(chunked):
    try:
        return chunked.nbytes
    except Exception:
        return 0


def _release(owner, handle):
    # Never touch handles inherited through fork or owned by a closed context.
    if owner.handle is not None and owner.pid == os.getpid():
        owner.release("chunked", handle)


def _evict(context, keep=None):
    global _bytes
    budget = _budget(context)
    while _bytes > budget and _entries:
        oldest = next((k for k in _entries if k != keep), None)
        if oldest is None:
            break
        _, handle, owner, nbytes = _entries.pop(oldest)
        _bytes -= nbytes
        stats["evictions"] += 1
        _release(owner, handle)


def acquire(context, chunked):
    """A new native reference for chunked (caller releases it) and the bytes copied."""
    global _bytes
    with _lock:
        k = key(chunked)
        entry = _entries.get(k)
        if entry is not None and entry[2] is context:
            _entries.move_to_end(k)
            stats["hits"] += 1
            context.lib.ma_chunked_retain(entry[1])
            return entry[1], 0
        stats["misses"] += 1
        handle, copied = context.import_chunked(chunked)
        stats["imported_bytes"] += copied
        if _budget(context) > 0:
            context.lib.ma_chunked_retain(handle)
            nbytes = _nbytes(chunked)
            _entries[k] = [chunked, handle, context, nbytes]
            _bytes += nbytes
            _evict(context, keep=k)
        return handle, copied


def register(context, chunked, handle):
    """Record that the native handle already holds chunked's rows (e.g. an
    exported result). Takes a new reference; the caller keeps its own."""
    global _bytes
    if _budget(context) <= 0:
        return
    with _lock:
        k = key(chunked)
        if k in _entries:
            return
        context.lib.ma_chunked_retain(handle)
        nbytes = _nbytes(chunked)
        _entries[k] = [chunked, handle, context, nbytes]
        _bytes += nbytes
        stats["registered"] += 1
        _evict(context, keep=k)


def clear():
    global _bytes
    with _lock:
        while _entries:
            _, (_, handle, owner, _) = _entries.popitem()
            _release(owner, handle)
        _bytes = 0


def resident_bytes():
    return _bytes
