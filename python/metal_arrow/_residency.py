"""Reuse handles only for exact, live PyArrow objects exported by this adapter.

An arbitrary Arrow array can alias writable NumPy or Arrow-pool memory even
when its buffers appear read-only. Every unregistered input goes through the
native validating importer on every call. Its own-export recognition can
still retain individual native buffers after checking the complete tree.
"""
import os
import threading
import weakref
from collections import OrderedDict
from functools import partial

from . import _ffi
from ._context import NativeError, _default_memory_limit

_lock = threading.RLock()
_entries = OrderedDict()  # (context, object id) -> (weak reference, native handle, logical bytes)
_bytes = 0
stats = {"hits": 0, "misses": 0, "imported_bytes": 0, "unregistered_imports": 0,
         "native_hit_bytes": 0, "zero_copy_bytes": 0, "direct_snapshot_imports": 0, "registered": 0, "evictions": 0}


def _budget():
    configured = os.environ.get("MA_RESIDENCY_BYTES")
    return int(configured) if configured else _default_memory_limit() // 2


def _check_context(context):
    if context.pid != os.getpid() or context.handle is None:
        raise NativeError(_ffi.ESTATE, "residency requires a live context in the current process")


def _remove(key):
    global _bytes
    _, handle, nbytes = _entries.pop(key)
    _bytes -= nbytes
    context, _ = key
    # The retained chunked handle owns its own native context reference,
    # including after Context.close(). Only its creating process releases it.
    if context.pid == os.getpid():
        context.release("chunked", handle)


def _forget_export(key, dead_ref):
    with _lock:
        entry = _entries.get(key)
        if entry is not None and entry[0] is dead_ref:
            _remove(key)


def _trim(budget):
    while _entries and _bytes > budget:
        _remove(next(iter(_entries)))
        stats["evictions"] += 1


def acquire(context, chunked, *, execution=None, copy_always=False):
    """Return a new caller-owned reference and the bytes copied by this import."""
    _check_context(context)
    with _lock:
        _trim(_budget())
        key = (context, id(chunked))
        entry = _entries.get(key)
        if not copy_always and entry is not None and entry[0]() is chunked:
            _entries.move_to_end(key)
            context.lib.ma_chunked_retain(entry[1])
            stats["hits"] += 1
            stats["native_hit_bytes"] += entry[2]
            return entry[1], 0

    if execution is None and not copy_always:
        handle, copied = context.import_chunked(chunked)
    else:
        snapshot = partial(context.import_array, execution=execution, copy_always=copy_always)
        handle, copied = context.import_chunked(chunked, import_array=snapshot)
    record_import(copied)
    return handle, copied


def record_import(copied, borrowed=0, *, direct_snapshot=False):
    """Count a successful column import and its logical copied and witnessed bytes."""
    with _lock:
        stats["misses"] += 1
        stats["unregistered_imports"] += 1
        stats["imported_bytes"] += copied
        stats["zero_copy_bytes"] += borrowed
        stats["direct_snapshot_imports"] += direct_snapshot


def export(context, handle, pa_type):
    """Export a native result and remember that exact object while it is live.

    Only this constructor creates a cache entry. The native result owns its
    immutable data, including children and dictionaries, and exports read-only
    Arrow buffers. A new wrapper or slice must go through import validation.
    The caller retains ownership of its handle.
    """
    global _bytes
    _check_context(context)
    result = context.export_chunked(handle, pa_type)
    with _lock:
        budget = _budget()
        _trim(budget)
        nbytes = result.nbytes
        if 0 < nbytes <= budget:
            key = (context, id(result))
            ref = weakref.ref(result, lambda dead: _forget_export(key, dead))
            _trim(budget - nbytes)
            _entries[key] = ref, handle, nbytes
            context.lib.ma_chunked_retain(handle)
            _bytes += nbytes
            stats["registered"] += 1
    return result


def clear():
    with _lock:
        while _entries:
            _remove(next(iter(_entries)))


def resident_bytes():
    with _lock:
        return _bytes


def _after_fork():
    # Another thread might have owned the lock at fork. The child must never
    # wait on it or release inherited handles.
    global _lock, _entries, _bytes
    _lock = threading.RLock()
    _entries = OrderedDict()
    _bytes = 0
    for name in stats:
        stats[name] = 0


os.register_at_fork(after_in_child=_after_fork)
